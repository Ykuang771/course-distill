"""Fast native C++ Silero VAD (via sherpa-onnx) + pause-aware speech block planning."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from course_distill.engines.qwen_segmentation import plan_long_chunks, split_inference_audio

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VAD_MODEL = ROOT / "assets" / "models" / "silero_vad.onnx"
SAMPLE_RATE = 16000


def detect_speech_windows(
    samples: np.ndarray,
    *,
    model_path: Path | str = DEFAULT_VAD_MODEL,
    threshold: float = 0.5,
    min_speech_sec: float = 0.25,
    min_silence_sec: float = 0.8,
) -> list[tuple[float, float]]:
    """Run native Silero VAD via sherpa_onnx on 16kHz float32 mono audio."""
    import sherpa_onnx

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(model_path)
    cfg.silero_vad.threshold = threshold
    cfg.silero_vad.min_silence_duration = min_silence_sec
    cfg.silero_vad.min_speech_duration = min_speech_sec
    cfg.silero_vad.max_speech_duration = 28.0
    cfg.sample_rate = SAMPLE_RATE
    cfg.num_threads = 2

    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
    win = 512
    n = len(samples)
    windows: list[tuple[float, float]] = []

    def _drain() -> None:
        while not vad.empty():
            seg = vad.front
            windows.append((seg.start / SAMPLE_RATE, (seg.start + len(seg.samples)) / SAMPLE_RATE))
            vad.pop()

    arr = np.ascontiguousarray(samples, dtype=np.float32)
    for off in range(0, n, win):
        chunk = arr[off : off + win]
        if len(chunk) < win:
            chunk = np.pad(chunk, (0, win - len(chunk)))
        vad.accept_waveform(chunk)
        _drain()
    vad.flush()
    _drain()

    total_sec = n / SAMPLE_RATE
    if not windows and total_sec > 0:
        return [(0.0, total_sec)]
    return [(max(0.0, s), min(total_sec, e)) for s, e in windows if e > s]


def plan_lecture_blocks(
    samples: np.ndarray,
    *,
    target_block_sec: float = 120.0,
    max_subclip_sec: float = 30.0,
    model_path: Path | str = DEFAULT_VAD_MODEL,
) -> tuple[list[dict], list[tuple[int, int, np.ndarray]]]:
    """Plan ~2-min anchor blocks [R###] and <=30s inference sub-clips for GPU batching."""
    duration = len(samples) / SAMPLE_RATE
    windows = detect_speech_windows(samples, model_path=model_path)
    long_chunks = plan_long_chunks(windows, duration, target=target_block_sec, silence_skip=10.0, padding=1.0)

    blocks: list[dict] = []
    subclips: list[tuple[int, int, np.ndarray]] = []
    for bi, (start, end) in enumerate(long_chunks):
        s_idx = max(0, round(start * SAMPLE_RATE))
        e_idx = min(len(samples), round(end * SAMPLE_RATE))
        seg = samples[s_idx:e_idx]
        if len(seg) < SAMPLE_RATE // 4:
            continue
        subs = split_inference_audio(seg, rate=SAMPLE_RATE, maximum=max_subclip_sec)
        blocks.append({
            "idx": bi,
            "start": start,
            "end": end,
            "subclip_count": len(subs),
            "subclip_starts": [(s_idx + offset) / SAMPLE_RATE for _clip, offset in subs],
        })
        for si, (clip, _offset) in enumerate(subs):
            subclips.append((bi, si, clip))
    return blocks, subclips
