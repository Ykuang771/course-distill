"""High-throughput batched faster-whisper (CTranslate2 FP16) engine for RTX 5070."""
from __future__ import annotations

import os
import time
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import numpy as np

from course_distill.engines.rows import join_speech
from course_distill.hardware import add_cuda_dll_dirs

SAMPLE_RATE = 16000

WHISPER_ALIASES = {
    "whisper-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "whisper-large-v3": "Systran/faster-whisper-large-v3",
    "large-v3": "Systran/faster-whisper-large-v3",
}


def _row(start: float, end: float, segments: list[dict]) -> dict:
    return {"start": start, "end": end, "text": join_speech([s["text"] for s in segments]), "segments": segments}


def glossary_prompt(terms: list[str] | None, language: str | None) -> str | None:
    """Prime Whisper with course terms, without a Chinese lead-in that would pull English speech to Chinese."""
    if not terms:
        return None
    if language == "zh":
        return "课程专业术语：" + "、".join(terms[:30])
    return ", ".join(terms[:30])


class FastWhisperASR:
    """CTranslate2 FP16 + BatchedInferencePipeline + Silero VAD."""

    def __init__(
        self,
        *,
        model_name: str = "whisper-turbo",
        batch_size: int = 16,
        compute_type: str = "float16",
        language: str | None = None,  # None = detect from the audio
    ):
        self.model_key = model_name
        self.model_id = WHISPER_ALIASES.get(model_name, model_name)
        self.batch_size = max(1, int(batch_size))
        self.compute_type = compute_type
        self.language = language
        self._model = None
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        add_cuda_dll_dirs()
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        self._model = WhisperModel(self.model_id, device="cuda", compute_type=self.compute_type)
        self._pipe = BatchedInferencePipeline(model=self._model)

    def unload(self) -> None:
        self._pipe = None
        self._model = None

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        *,
        terms: list[str] | None = None,
        target_block_sec: float = 120.0,
        progress_cb: Callable[[int, int, float], None] | None = None,
    ) -> tuple[list[dict], dict]:
        """Transcribe float32 16kHz mono PCM and group segments into ~2-min [R###] blocks."""
        self.load()
        t0 = time.monotonic()
        audio_sec = len(samples) / SAMPLE_RATE
        prompt = glossary_prompt(terms, self.language)

        audio_f32 = np.ascontiguousarray(samples, dtype=np.float32)
        segs_iter, _info = self._pipe.transcribe(
            audio_f32,
            language=self.language,
            batch_size=self.batch_size,
            initial_prompt=prompt,
            vad_filter=True,
            beam_size=5,
            condition_on_previous_text=False,
        )

        rows: list[dict] = []
        cur_start: float | None = None
        cur_end: float = 0.0
        cur_parts: list[dict] = []

        for seg in segs_iter:
            txt = seg.text.strip()
            if not txt:
                continue
            if cur_start is None:
                cur_start = float(seg.start)
            if cur_parts and (float(seg.end) - cur_start) > target_block_sec:
                rows.append(_row(cur_start, cur_end, cur_parts))
                cur_start = float(seg.start)
                cur_parts = []
            cur_parts.append({"start": float(seg.start), "end": float(seg.end), "text": txt})
            cur_end = float(seg.end)
            if progress_cb and audio_sec > 0:
                progress_cb(min(int(cur_end), int(audio_sec)), int(audio_sec), time.monotonic() - t0)

        if cur_parts and cur_start is not None:
            rows.append(_row(cur_start, cur_end, cur_parts))

        elapsed = time.monotonic() - t0
        stats = {
            "engine": self.model_key,
            "model_id": self.model_id,
            "batch_size": self.batch_size,
            "audio_sec": round(audio_sec, 1),
            "elapsed_sec": round(elapsed, 2),
            "speed_x": round(audio_sec / max(elapsed, 0.01), 1),
            "blocks": len(rows),
        }
        return rows, stats
