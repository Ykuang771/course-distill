"""Adaptive cross-platform setup, hardware doctor, and interactive login wizard."""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from course_distill.accounts import list_accounts, load_account, save_standalone_store, _read_standalone_store
from course_distill.engines.vad import DEFAULT_VAD_MODEL
from course_distill.hardware import PROFILE_PATH, detect_hardware, save_calibrated_profile


def _check_asr_model_cache(engine_name: str) -> str | None:
    """Return local cached path if the specified ASR model is already downloaded, else None."""
    if engine_name in ("qwen", "qwen3-asr", "qwen3-asr-1.7b", "qwen3-asr-0.6b"):
        from course_distill.engines.asr_qwen import is_qwen_cached
        p = is_qwen_cached(engine_name)
        return str(p) if p else None
    if engine_name in ("sensevoice", "sensevoice-onnx", "cpu"):
        from course_distill.engines.asr_onnx import is_sensevoice_cached
        p = is_sensevoice_cached()
        return str(p) if p else None
    if engine_name in ("whisper-turbo", "large-v3-turbo", "whisper-large-v3", "large-v3"):
        from course_distill.engines.asr_whisper import WHISPER_ALIASES
        repo_id = WHISPER_ALIASES.get(engine_name, engine_name)
        slug = repo_id.replace("/", "--")
        hf_snaps = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{slug}" / "snapshots"
        if hf_snaps.is_dir():
            snaps = sorted([p for p in hf_snaps.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
            if snaps and (snaps[0] / "model.bin").is_file():
                return str(snaps[0])
        return None
    return None


def _target_engine_after_setup(hw) -> str:
    """Return the ASR engine expected after `setup --apply` finishes installing tier dependencies."""
    if hw.tier in ("tier1_cuda_high", "tier2_cuda_mid"):
        return "qwen3-asr-1.7b"
    if hw.tier == "tier3_cuda_low":
        return "qwen3-asr-0.6b"
    return hw.recommended_asr_engine


def download_recommended_models(engine: str | None = None, *, check_only: bool = False, hw=None) -> dict:
    """Pre-fetch & verify the hardware-matched ASR model (ModelScope first, HF/GitHub fallback)."""
    import time

    hw = hw or detect_hardware(use_saved_override=True)
    chosen = engine or hw.recommended_asr_engine
    existing = _check_asr_model_cache(chosen)
    vad_ok = DEFAULT_VAD_MODEL.is_file()
    ocr_ok = _has_pkg("rapidocr_onnxruntime")

    if check_only:
        return {
            "tier": hw.tier,
            "engine": chosen,
            "cached": existing is not None,
            "model_path": existing or "",
            "vad_bundled": vad_ok,
            "ocr_bundled": ocr_ok,
            "download_hint": "" if existing else f"course-distill download-models --engine {chosen}",
        }

    if existing is not None:
        return {
            "tier": hw.tier,
            "engine": chosen,
            "status": "already_cached",
            "model_path": existing,
            "vad_bundled": vad_ok,
            "ocr_bundled": ocr_ok,
            "elapsed_sec": 0.0,
        }

    t0 = time.monotonic()
    if chosen in ("qwen", "qwen3-asr", "qwen3-asr-1.7b", "qwen3-asr-0.6b"):
        from course_distill.engines.asr_qwen import _resolve_local_qwen_dir
        path = _resolve_local_qwen_dir(chosen)
    elif chosen in ("sensevoice", "sensevoice-onnx", "cpu"):
        from course_distill.engines.asr_onnx import ensure_sensevoice_model
        model_file, _tokens = ensure_sensevoice_model()
        path = str(model_file.parent)
    elif chosen in ("whisper-turbo", "large-v3-turbo", "whisper-large-v3", "large-v3"):
        from course_distill.engines.asr_whisper import WHISPER_ALIASES
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import snapshot_download
        repo_id = WHISPER_ALIASES.get(chosen, chosen)
        path = snapshot_download(repo_id)
    else:
        raise ValueError(f"Unsupported ASR engine for model download: {chosen}")

    return {
        "tier": hw.tier,
        "engine": chosen,
        "status": "downloaded",
        "model_path": path,
        "vad_bundled": vad_ok,
        "ocr_bundled": ocr_ok,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _probe_hub_speed() -> str:
    """Return 'modelscope' if China domestic CDN responds faster, else 'huggingface'."""
    import time
    import requests

    def _ping(url: str) -> float:
        t0 = time.monotonic()
        try:
            requests.head(url, timeout=3)
            return time.monotonic() - t0
        except Exception:
            return 99.0

    ms = _ping("https://modelscope.cn")
    hf = _ping("https://huggingface.co")
    return "modelscope" if ms <= hf else "huggingface"


def run_doctor() -> dict:
    """Comprehensive environment health check for any Windows/macOS/Linux machine."""
    hw = detect_hardware(use_saved_override=True)
    checks = {
        "hardware": hw.to_dict(),
        "packages": {
            "pymupdf": _has_pkg("pymupdf"),
            "python_pptx": _has_pkg("pptx"),
            "rapidocr_onnxruntime": _has_pkg("rapidocr_onnxruntime"),
            "sherpa_onnx": _has_pkg("sherpa_onnx"),
            "torch": _has_pkg("torch"),
            "qwen_asr": _has_pkg("qwen_asr"),
            "faster_whisper": _has_pkg("faster_whisper"),
            "mlx": _has_pkg("mlx"),
        },
        "ffmpeg": shutil.which("ffmpeg") or "MISSING",
        "recommended_model_hub": _probe_hub_speed(),
        "models": download_recommended_models(hw.recommended_asr_engine, check_only=True, hw=hw),
        "uv_cache_dir": os.environ.get("UV_CACHE_DIR", "(default — on Windows set to same drive as repo to avoid copying PyTorch!)"),
        "accounts": list_accounts(),
        "calibrated_profile_exists": PROFILE_PATH.is_file(),
    }

    warnings: list[str] = []
    if not checks["models"]["cached"]:
        warnings.append(
            f"Recommended ASR model '{hw.recommended_asr_engine}' is not cached yet. "
            f"Run `course-distill download-models` (or `course-distill setup --apply`) to pre-fetch from ModelScope/HF."
        )
    if not hw.ffmpeg_available:
        warnings.append("ffmpeg not found in PATH. Install via `winget install Gyan.FFmpeg` (Windows) or `brew install ffmpeg` (macOS).")
    if hw.gpu_vendor == "nvidia" and not hw.cuda_available:
        warnings.append(
            f"Detected {hw.gpu_name} ({hw.vram_gb} GB, sm_{hw.compute_cap.replace('.','')}), "
            f"but CUDA PyTorch is not installed. Run `course-distill setup --apply` to install matching wheel ({hw.recommended_torch_index})."
        )
    if hw.tier in ("tier1_cuda_high", "tier2_cuda_mid", "tier3_cuda_low") and not _has_pkg("qwen_asr"):
        warnings.append("qwen-asr not installed; run `course-distill setup --apply` or use `--engine sensevoice-onnx`.")
    if not _has_pkg("sherpa_onnx"):
        warnings.append("sherpa-onnx not installed (needed for fast native Silero VAD & CPU SenseVoice ASR).")
    if os.name == "nt" and not os.environ.get("UV_CACHE_DIR"):
        warnings.append("Tip: Set UV_CACHE_DIR on the same drive as your projects (e.g. D:\\.uv-cache) so uv hardlinks PyTorch with 0 extra disk space.")

    checks["warnings"] = warnings
    return checks


def build_install_plan(hw=None) -> dict:
    """Generate the exact hardware-adaptive installation commands for this machine."""
    hw = hw or detect_hardware(use_saved_override=False)
    py = sys.executable
    cmds: list[list[str]] = []
    notes: list[str] = []

    installer = ["uv", "pip", "install", "--python", py] if shutil.which("uv") else [py, "-m", "pip", "install"]

    # Base lightweight packages (always needed)
    base_pkgs = [
        "requests", "beautifulsoup4", "cryptography", "pycryptodome", "pyotp",
        "tzdata", "pillow", "imagehash", "numpy", "scipy",
        "pymupdf", "python-pptx", "rapidocr-onnxruntime", "sherpa-onnx",
    ]
    if os.name == "nt":
        base_pkgs.append("pywin32")
    elif platform.system() == "Darwin":
        base_pkgs.append("keyring")
    cmds.append([*installer, *base_pkgs])

    if hw.tier in ("tier1_cuda_high", "tier2_cuda_mid", "tier3_cuda_low"):
        if not hw.cuda_available:
            cmds.append([*installer, "--index-url", hw.recommended_torch_index, "torch"])
        cmds.append([*installer, "qwen-asr", "transformers", "accelerate"])
        model_tag = "Qwen3-ASR-1.7B" if hw.tier != "tier3_cuda_low" else "Qwen3-ASR-0.6B"
        notes.append(f"Selected NVIDIA {hw.tier}: {model_tag} BF16 (batch_size={hw.qwen_batch_size}) + {hw.ocr_workers}-proc CPU RapidOCR.")
    elif hw.tier == "tier4_apple_silicon":
        cmds.append([*installer, "mlx", "mlx-lm"])
        notes.append("Selected Apple Silicon Mac: SenseVoice-ONNX ready immediately; MLX installed for Apple GPU acceleration.")
    else:
        notes.append("Selected Tier 5 CPU-Only mode: ZERO PyTorch/CUDA needed! Uses sherpa-onnx SenseVoice-Small INT8 (~15-30x realtime on pure CPU).")

    return {
        "tier": hw.tier,
        "gpu": f"{hw.gpu_name} ({hw.vram_gb} GB)",
        "recommended_asr_engine": _target_engine_after_setup(hw),
        "notes": notes,
        "commands": [" ".join(c) for c in cmds],
        "_raw_commands": cmds,
    }


def _reprobe_hardware_fresh() -> dict:
    """Probe hardware in a fresh child interpreter so newly installed wheels (e.g. CUDA torch) are seen."""
    importlib.invalidate_caches()
    try:
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import json; from course_distill.hardware import detect_hardware; "
                "print(json.dumps(detect_hardware(use_saved_override=False).to_dict()))",
            ],
            text=True,
            timeout=30,
        )
        return json.loads(out)
    except Exception:
        return detect_hardware(use_saved_override=False).to_dict()


def run_adaptive_setup(*, apply: bool = False, skip_models: bool = False) -> dict:
    """Detect hardware, print (or execute with --apply) install plan, save profile, and pre-fetch ASR model."""
    hw = detect_hardware(use_saved_override=False)
    plan = build_install_plan(hw)
    target_engine = _target_engine_after_setup(hw)
    if not skip_models:
        plan["model_prefetch"] = download_recommended_models(target_engine, check_only=True, hw=hw)
    executed = []
    if apply:
        for cmd in plan["_raw_commands"]:
            print(f"[SETUP] Running: {' '.join(cmd)}", flush=True)
            subprocess.check_call(cmd)
            executed.append(" ".join(cmd))
        # Re-detect in a fresh interpreter after install and persist optimal defaults
        hw_after = _reprobe_hardware_fresh()
        saved = save_calibrated_profile({
            "tier": hw_after["tier"],
            "recommended_asr_engine": hw_after["recommended_asr_engine"],
            "qwen_batch_size": hw_after["qwen_batch_size"],
            "whisper_batch_size": hw_after["whisper_batch_size"],
            "ocr_workers": hw_after["ocr_workers"],
        })
        plan["saved_profile"] = str(saved)
        if not skip_models:
            post_engine = hw_after["recommended_asr_engine"]
            print(f"[SETUP] Pre-fetching recommended ASR model '{post_engine}' (ModelScope first)...", flush=True)
            plan["model_prefetch"] = download_recommended_models(post_engine, check_only=False)
    plan.pop("_raw_commands", None)
    plan["applied"] = apply
    plan["executed"] = executed
    return plan


def run_interactive_login(account_name: str = "account1") -> dict:
    """Interactive CLI wizard to store credentials securely (DPAPI on Windows / Keychain on macOS)."""
    import getpass

    print(f"Configuring Course_Distill account '{account_name}' (stored encrypted outside Git repo):")
    student_id = input("  Student ID (学号): ").strip()
    password = getpass.getpass("  UIS Password (密码，输入不回显): ").strip()
    otp_secret = input("  TOTP 2FA Secret (可选，直接回车跳过): ").strip()
    mcp_ans = input("  Enable VPS fudan-campus MCP hook for this account? [y/N]: ").strip().lower()
    mcp_enabled = mcp_ans in ("y", "yes", "1")
    out_dir = input("  Default output directory (可选，直接回车跳过): ").strip()

    store = _read_standalone_store()
    store[account_name] = {
        "student_id": student_id,
        "password": password,
        "otp_secret": otp_secret,
        "access_mode": "auto",
        "mcp_enabled": mcp_enabled,
        "mcp_server": "fudan-campus" if mcp_enabled else "",
        "vps_endpoint": "",
        "default_output_dir": out_dir,
    }
    path = save_standalone_store(store)
    return {"account": account_name, "store_path": str(path), "mcp_enabled": mcp_enabled}
