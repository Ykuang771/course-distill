"""Cross-platform 5-tier hardware auto-detection and adaptive engine selection.

Supported Hardware Tiers:
  - Tier 1 (cuda_high):   NVIDIA GPU >= 12 GB VRAM -> Qwen3-ASR-1.7B BF16 (B=16)
  - Tier 2 (cuda_mid):    NVIDIA GPU 7.5-11.5 GB   -> Qwen3-ASR-1.7B BF16 (B=12, RTX 5070 Laptop sweet spot)
  - Tier 3 (cuda_low):    NVIDIA GPU 4.0-7.4 GB    -> Qwen3-ASR-0.6B BF16 (B=8, ~2.8 GB peak VRAM)
  - Tier 4 (apple_mlx):   Apple Silicon (M1-M4)    -> Qwen3-ASR MLX (1.7B on >=16GB RAM, 0.6B on 8GB RAM)
  - Tier 5 (cpu_fast):    CPU-only / iGPU laptops  -> sherpa-onnx SenseVoice-Small INT8 (~15-30x RT on pure CPU!)

Also detects NVIDIA compute capability (e.g. Blackwell sm_120 -> cu128 vs Ada/Ampere -> cu124),
system RAM, ffmpeg availability, and supports user-calibrated overrides in
``~/.config/course_distill/hardware_profile.json``.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


PROFILE_PATH = Path.home() / ".config" / "course_distill" / "hardware_profile.json"


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    cpu_count: int
    ram_gb: float
    gpu_vendor: str
    gpu_name: str
    vram_gb: float
    compute_cap: str
    recommended_torch_index: str
    cuda_available: bool
    ort_cuda_available: bool
    ffmpeg_available: bool
    tier: str
    recommended_asr_engine: str
    qwen_batch_size: int
    whisper_batch_size: int
    ocr_workers: int
    ocr_intra_threads: int
    ocr_use_gpu: bool
    download_workers: int

    def to_dict(self) -> dict:
        return asdict(self)


def add_cuda_dll_dirs() -> list[str]:
    """Expose bundled NVIDIA CUDA/cuDNN DLLs to onnxruntime-gpu & ctranslate2 on Windows."""
    added: list[str] = []
    if os.name != "nt":
        return added
    roots = [
        Path(sys.prefix) / "Lib" / "site-packages",
        Path(__file__).resolve().parents[1] / ".venv" / "Lib" / "site-packages",
    ]
    subdirs = [
        Path("nvidia/cublas/bin"),
        Path("nvidia/cudnn/bin"),
        Path("nvidia/cuda_runtime/bin"),
        Path("nvidia/cuda_nvrtc/bin"),
        Path("torch/lib"),
    ]
    current_path = os.environ.get("PATH", "")
    for root in roots:
        for rel in subdirs:
            cand = root / rel
            if cand.is_dir():
                s = str(cand)
                try:
                    os.add_dll_directory(s)
                except OSError:
                    pass
                if s not in current_path:
                    current_path = s + os.pathsep + current_path
                added.append(s)
    os.environ["PATH"] = current_path
    return added


def _probe_ram_gb() -> float:
    try:
        import psutil
        return round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except Exception:
        pass
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return round(int(out) / (1024 ** 3), 1)
        except Exception:
            pass
    if os.name == "posix" and Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 ** 2), 1)
    return 16.0


def _probe_nvidia_smi() -> tuple[str, float, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return "", 0.0, ""
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        name = parts[0] if len(parts) > 0 else ""
        mem_gb = round(float(parts[1]) / 1024.0, 2) if len(parts) > 1 else 0.0
        cap = parts[2] if len(parts) > 2 else ""
        return name, mem_gb, cap
    except Exception:
        return "", 0.0, ""


def _torch_index_for_cap(compute_cap: str) -> str:
    """Select cu128 for RTX 50-series Blackwell (sm_120+); cu124 for older CUDA GPUs."""
    try:
        major = int(compute_cap.split(".")[0])
        if major >= 10:
            return "https://download.pytorch.org/whl/cu128"
    except Exception:
        pass
    return "https://download.pytorch.org/whl/cu124"


def detect_hardware(*, use_saved_override: bool = True) -> HardwareProfile:
    """Detect OS/CPU/RAM/GPU/VRAM and return an adaptive 5-tier pipeline profile."""
    add_cuda_dll_dirs()
    os_name = platform.system().lower()
    arch = platform.machine().lower()
    cpu_count = os.cpu_count() or 8
    ram_gb = _probe_ram_gb()
    ffmpeg_ok = shutil.which("ffmpeg") is not None

    gpu_name, vram_gb, compute_cap = _probe_nvidia_smi()
    gpu_vendor = "nvidia" if gpu_name else ("apple" if (os_name == "darwin" and "arm" in arch) else "none")

    cuda_available = False
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except Exception:
        pass
    if not cuda_available:
        try:
            import ctranslate2
            cuda_available = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            pass

    ort_cuda = False
    try:
        import onnxruntime as ort
        ort_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        pass

    torch_idx = _torch_index_for_cap(compute_cap) if gpu_vendor == "nvidia" else ""

    if gpu_vendor == "nvidia" and vram_gb >= 11.5:
        tier = "tier1_cuda_high"
        rec_asr = "qwen3-asr-1.7b" if cuda_available else "sensevoice-onnx"
        qwen_bs, whisper_bs = 16, 24
    elif gpu_vendor == "nvidia" and vram_gb >= 7.5:
        tier = "tier2_cuda_mid"
        rec_asr = "qwen3-asr-1.7b" if cuda_available else "sensevoice-onnx"
        qwen_bs, whisper_bs = 12, 16
    elif gpu_vendor == "nvidia" and vram_gb >= 3.8:
        tier = "tier3_cuda_low"
        rec_asr = "qwen3-asr-0.6b" if cuda_available else "sensevoice-onnx"
        qwen_bs, whisper_bs = 8, 8
    elif gpu_vendor == "apple":
        tier = "tier4_apple_silicon"
        rec_asr = "sensevoice-onnx"  # Fast zero-CUDA default; MLX Qwen3-ASR supported when mlx installed
        try:
            import mlx.core  # noqa: F401
            rec_asr = "qwen3-asr-1.7b" if ram_gb >= 15.0 else "qwen3-asr-0.6b"
        except Exception:
            pass
        qwen_bs, whisper_bs = (4 if ram_gb >= 15.0 else 2), 8
    else:
        tier = "tier5_cpu_only"
        rec_asr = "sensevoice-onnx"
        qwen_bs, whisper_bs = 1, 4

    ocr_workers = max(2, min(8, cpu_count // 4)) if cpu_count >= 8 else max(1, cpu_count // 2)
    ocr_intra = 2 if cpu_count >= 16 else (2 if cpu_count >= 8 else 4)

    profile = HardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_count=cpu_count,
        ram_gb=ram_gb,
        gpu_vendor=gpu_vendor,
        gpu_name=gpu_name or ("Apple Silicon" if gpu_vendor == "apple" else "CPU-Only"),
        vram_gb=vram_gb,
        compute_cap=compute_cap,
        recommended_torch_index=torch_idx,
        cuda_available=cuda_available,
        ort_cuda_available=ort_cuda,
        ffmpeg_available=ffmpeg_ok,
        tier=tier,
        recommended_asr_engine=rec_asr,
        qwen_batch_size=qwen_bs,
        whisper_batch_size=whisper_bs,
        ocr_workers=ocr_workers,
        ocr_intra_threads=ocr_intra,
        ocr_use_gpu=ort_cuda,
        download_workers=12 if cpu_count >= 8 else 6,
    )

    if use_saved_override and PROFILE_PATH.is_file():
        try:
            saved = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
            for k in ("recommended_asr_engine", "qwen_batch_size", "whisper_batch_size", "ocr_workers"):
                if k in saved and saved[k]:
                    setattr(profile, k, saved[k])
        except Exception:
            pass

    return profile


def save_calibrated_profile(overrides: dict) -> Path:
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    current = {}
    if PROFILE_PATH.is_file():
        try:
            current = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    current.update(overrides)
    PROFILE_PATH.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return PROFILE_PATH
