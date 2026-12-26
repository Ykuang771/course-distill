"""High-throughput batched Qwen3-ASR engine supporting both 1.7B (8GB+ VRAM) and 0.6B (4-6GB VRAM).

Empirical RTX 5070 Laptop (8 GB VRAM, sm_120, BF16 + TF32 + SDPA) results on 10-min medical lecture:
  - Legacy iCourseNotes (B=1~2):        ~16.3 min / 100-min lecture (~6x realtime)
  - Course_Distill bucketed BF16 B=12:   ~2.4 min / 100-min lecture (41.4x realtime, 6.51 GB peak VRAM)

Auto-downloads from ModelScope (fast China CDN) or HuggingFace fallback if model isn't cached yet,
with automatic OOM backoff (B -> B/2 -> 1) and context-echo hallucination guard.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from course_distill.engines.qwen_model import RATE
from course_distill.engines.qwen_quality import context_echo
from course_distill.engines.qwen_segmentation import deduplicated_chunk_rows
from course_distill.engines.vad import plan_lecture_blocks

QWEN_MODELS = {
    "qwen": "Qwen/Qwen3-ASR-1.7B",
    "qwen3-asr": "Qwen/Qwen3-ASR-1.7B",
    "qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
    "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
}


def _download_from_modelscope(repo_id: str, dst: Path) -> str:
    import requests

    dst.mkdir(parents=True, exist_ok=True)
    r = requests.get(
        f"https://modelscope.cn/api/v1/models/{repo_id}/repo/files",
        params={"Recursive": "true"},
        timeout=15,
    )
    r.raise_for_status()
    files = (r.json().get("Data") or {}).get("Files") or []
    keep_ext = (".json", ".safetensors", ".txt", ".model")
    for f in files:
        if f.get("Type") != "blob":
            continue
        rel = f["Path"]
        if not any(rel.endswith(ext) for ext in keep_ext):
            continue
        size = int(f.get("Size") or 0)
        out_f = dst / rel
        out_f.parent.mkdir(parents=True, exist_ok=True)
        if out_f.exists() and size > 0 and out_f.stat().st_size == size:
            continue
        url = f"https://modelscope.cn/models/{repo_id}/resolve/master/{rel}"
        print(f"[ModelScope] Downloading {repo_id}/{rel} ({size/1e6:.1f} MB)...", flush=True)
        with requests.get(url, stream=True, timeout=(15, 120)) as resp:
            resp.raise_for_status()
            tmp = out_f.with_suffix(out_f.suffix + ".tmp")
            with open(tmp, "wb") as fp:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fp.write(chunk)
            tmp.replace(out_f)
    (dst / ".complete").write_text(f"{repo_id}\n", encoding="utf-8")
    return str(dst)


def is_qwen_cached(model_key: str = "qwen3-asr-1.7b") -> Path | None:
    """Return local cached directory if a complete Qwen3-ASR snapshot is already on disk."""
    repo_id = QWEN_MODELS.get(model_key, model_key)
    slug = repo_id.replace("/", "--")

    # 1. Existing HuggingFace cache
    hf_snaps = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{slug}" / "snapshots"
    if hf_snaps.is_dir():
        snaps = sorted([p for p in hf_snaps.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
        for snap in snaps:
            if (snap / "config.json").is_file() and any(snap.glob("*.safetensors")):
                return snap

    # 2. Local Course_Distill ModelScope cache (require .complete marker + config.json + weights)
    ms_dir = Path.home() / ".cache" / "course_distill" / "models" / slug
    if (ms_dir / ".complete").is_file() and (ms_dir / "config.json").is_file() and any(ms_dir.glob("*.safetensors")):
        return ms_dir

    return None


def _resolve_local_qwen_dir(model_key: str = "qwen3-asr-1.7b", model_dir: str | Path | None = None) -> str:
    if model_dir and Path(model_dir).is_dir():
        return str(model_dir)
    cached = is_qwen_cached(model_key)
    if cached is not None:
        return str(cached)

    repo_id = QWEN_MODELS.get(model_key, model_key)
    slug = repo_id.replace("/", "--")
    ms_dir = Path.home() / ".cache" / "course_distill" / "models" / slug

    # 3. Try ModelScope first (fast & reliable in mainland China), fall back to HuggingFace
    try:
        return _download_from_modelscope(repo_id, ms_dir)
    except Exception:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id, allow_patterns=["*.json", "*.safetensors", "*.txt"])


class FastQwenASR:
    """Length-bucketed batched Qwen3-ASR (1.7B or 0.6B) on CUDA (BF16 + TF32 + SDPA)."""

    def __init__(
        self,
        *,
        model_key: str = "qwen3-asr-1.7b",
        model_dir: str | Path | None = None,
        batch_size: int = 12,
        language: str = "Chinese",
        max_new_tokens: int = 512,
    ):
        self.model_key = model_key
        self.model_dir = _resolve_local_qwen_dir(model_key, model_dir)
        self.batch_size = max(1, int(batch_size))
        self.language = language
        self.max_new_tokens = max_new_tokens
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from qwen_asr import Qwen3ASRModel

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self._model = Qwen3ASRModel.from_pretrained(
            self.model_dir,
            device_map="cuda:0",
            dtype=dtype,
            attn_implementation="sdpa",
            max_inference_batch_size=self.batch_size,
            max_new_tokens=self.max_new_tokens,
            local_files_only=True,
        )

    def unload(self) -> None:
        if self._model is not None:
            import torch
            del self._model
            self._model = None
            torch.cuda.empty_cache()

    def _transcribe_batch(self, clips: list[np.ndarray], context: str) -> list[str]:
        import torch

        self._model.max_inference_batch_size = len(clips)
        with torch.inference_mode():
            outputs = self._model.transcribe(
                audio=[(c, RATE) for c in clips],
                context=context,
                language=self.language,
            )
        return [o.text.strip() for o in outputs]

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        *,
        terms: list[str] | None = None,
        progress_cb: Callable[[int, int, float], None] | None = None,
    ) -> tuple[list[dict], dict]:
        """Transcribe float32 16kHz mono PCM into anchored [R###] rows."""
        self.load()
        import torch

        t0 = time.monotonic()
        blocks, subclips = plan_lecture_blocks(samples, target_block_sec=120.0, max_subclip_sec=30.0)
        if not subclips:
            return [], {"audio_sec": len(samples) / RATE, "elapsed_sec": 0.0, "blocks": 0, "subclips": 0}

        context = ("术语：" + "、".join(terms[:30])) if terms else ""

        indexed = list(enumerate(subclips))
        indexed.sort(key=lambda pair: len(pair[1][2]), reverse=True)

        decoded: dict[int, str] = {}
        active_bs = self.batch_size
        pos = 0
        total = len(indexed)

        while pos < total:
            batch_items = indexed[pos : pos + active_bs]
            batch_audio = [item[1][2] for item in batch_items]
            try:
                texts = self._transcribe_batch(batch_audio, context)
            except RuntimeError as err:
                if "out of memory" in str(err).lower() and active_bs > 1:
                    torch.cuda.empty_cache()
                    active_bs = max(1, active_bs // 2)
                    continue
                raise

            for (orig_i, (_bi, _si, clip)), text in zip(batch_items, texts):
                if context and context_echo(text, context):
                    text = self._transcribe_batch([clip], "")[0]
                decoded[orig_i] = text

            pos += len(batch_items)
            if progress_cb:
                progress_cb(pos, total, time.monotonic() - t0)

        block_parts: dict[int, list[tuple[int, str]]] = {}
        for orig_i, (bi, si, _clip) in enumerate(subclips):
            block_parts.setdefault(bi, []).append((si, decoded.get(orig_i, "")))

        raw_rows = []
        for blk in blocks:
            bi = blk["idx"]
            parts = [t for _, t in sorted(block_parts.get(bi, []), key=lambda x: x[0]) if t]
            raw_rows.append({
                "start": blk["start"],
                "end": blk["end"],
                "text": "".join(parts),
            })

        deduped = deduplicated_chunk_rows(raw_rows)
        elapsed = time.monotonic() - t0
        audio_sec = len(samples) / RATE
        stats = {
            "engine": self.model_key,
            "batch_size": active_bs,
            "audio_sec": round(audio_sec, 1),
            "elapsed_sec": round(elapsed, 2),
            "speed_x": round(audio_sec / max(elapsed, 0.01), 1),
            "blocks": len(deduped),
            "subclips": total,
        }
        return deduped, stats
