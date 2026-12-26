"""Ultra-fast CPU / Low-VRAM ONNX ASR engine (SenseVoice-Small INT8 via sherpa-onnx).

Designed for Tier 4/5 laptops (MacBooks without MLX, Intel/AMD thin-and-light laptops,
or <4 GB GPUs): non-autoregressive ONNX INT8 achieves ~15-30x realtime on pure CPU
with native Chinese + English code-switching support and ZERO PyTorch/CUDA requirement!
"""
from __future__ import annotations

import os
import tarfile
import time
from pathlib import Path
from typing import Callable

import numpy as np

from course_distill.engines.vad import SAMPLE_RATE, plan_lecture_blocks

SENSEVOICE_URLS = [
    # GitHub release (fast overseas) + ModelScope mirror fallback
    "https://modelscope.cn/models/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/master/model.int8.onnx",
]
SENSEVOICE_REPO_MS = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"


def is_sensevoice_cached(cache_dir: Path | None = None) -> Path | None:
    root = cache_dir or (Path.home() / ".cache" / "course_distill" / "models" / "sensevoice-int8")
    model_file = root / "model.int8.onnx"
    tokens_file = root / "tokens.txt"
    if model_file.is_file() and model_file.stat().st_size > 0 and tokens_file.is_file() and tokens_file.stat().st_size > 0:
        return root
    return None


def ensure_sensevoice_model(cache_dir: Path | None = None) -> tuple[Path, Path]:
    """Ensure SenseVoice-Small INT8 ONNX + tokens.txt exist locally (auto-download ~230 MB)."""
    import requests

    root = cache_dir or (Path.home() / ".cache" / "course_distill" / "models" / "sensevoice-int8")
    root.mkdir(parents=True, exist_ok=True)
    model_file = root / "model.int8.onnx"
    tokens_file = root / "tokens.txt"

    if is_sensevoice_cached(root) is not None:
        return model_file, tokens_file

    # Try ModelScope direct file download first (~230 MB, fast in mainland China)
    for fname in ("tokens.txt", "model.int8.onnx"):
        dst = root / fname
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        url = f"https://modelscope.cn/models/{SENSEVOICE_REPO_MS}/resolve/master/{fname}"
        print(f"[SenseVoice] Downloading {fname} from ModelScope...", flush=True)
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as resp:
                resp.raise_for_status()
                tmp = dst.with_suffix(dst.suffix + ".tmp")
                with open(tmp, "wb") as fp:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fp.write(chunk)
                tmp.replace(dst)
        except Exception:
            # Fallback to GitHub tar.bz2 release
            tar_url = (
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
                "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2"
            )
            print(f"[SenseVoice] ModelScope unavailable, downloading tarball from GitHub...", flush=True)
            tar_path = root / "sensevoice.tar.bz2"
            with requests.get(tar_url, stream=True, timeout=(15, 180)) as resp:
                resp.raise_for_status()
                with open(tar_path, "wb") as fp:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fp.write(chunk)
            with tarfile.open(tar_path, "r:bz2") as tf:
                for member in tf.getmembers():
                    base = Path(member.name).name
                    if base in ("model.int8.onnx", "tokens.txt"):
                        fobj = tf.extractfile(member)
                        if fobj:
                            (root / base).write_bytes(fobj.read())
            tar_path.unlink(missing_ok=True)
            break

    return model_file, tokens_file


class FastSenseVoiceONNX:
    """Zero-CUDA non-autoregressive SenseVoice-Small INT8 ASR via sherpa-onnx."""

    def __init__(self, *, num_threads: int | None = None, model_dir: Path | None = None):
        self.num_threads = num_threads or max(2, min(8, (os.cpu_count() or 8) // 2))
        self.model_dir = model_dir
        self._recognizer = None

    def load(self) -> None:
        if self._recognizer is not None:
            return
        import sherpa_onnx

        model_file, tokens_file = ensure_sensevoice_model(self.model_dir)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_file),
            tokens=str(tokens_file),
            num_threads=self.num_threads,
            use_itn=True,
            debug=False,
        )

    def unload(self) -> None:
        self._recognizer = None

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        *,
        terms: list[str] | None = None,
        progress_cb: Callable[[int, int, float], None] | None = None,
    ) -> tuple[list[dict], dict]:
        """Transcribe float32 16kHz mono PCM into anchored [R###] blocks on pure CPU."""
        self.load()
        t0 = time.monotonic()
        blocks, subclips = plan_lecture_blocks(samples, target_block_sec=120.0, max_subclip_sec=28.0)
        if not subclips:
            return [], {"engine": "sensevoice-onnx", "audio_sec": 0.0, "elapsed_sec": 0.0, "blocks": 0}

        block_parts: dict[int, list[tuple[int, str]]] = {}
        total = len(subclips)
        for i, (bi, si, clip) in enumerate(subclips, 1):
            stream = self._recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(clip, dtype=np.float32))
            self._recognizer.decode_stream(stream)
            txt = (stream.result.text or "").strip()
            if txt:
                block_parts.setdefault(bi, []).append((si, txt))
            if progress_cb and (i % 8 == 0 or i == total):
                progress_cb(i, total, time.monotonic() - t0)

        rows = []
        for blk in blocks:
            bi = blk["idx"]
            parts = [t for _, t in sorted(block_parts.get(bi, []), key=lambda x: x[0]) if t]
            if parts:
                rows.append({"start": blk["start"], "end": blk["end"], "text": "".join(parts)})

        elapsed = time.monotonic() - t0
        audio_sec = len(samples) / SAMPLE_RATE
        stats = {
            "engine": "sensevoice-onnx",
            "threads": self.num_threads,
            "audio_sec": round(audio_sec, 1),
            "elapsed_sec": round(elapsed, 2),
            "speed_x": round(audio_sec / max(elapsed, 0.01), 1),
            "blocks": len(rows),
            "subclips": total,
        }
        return rows, stats
