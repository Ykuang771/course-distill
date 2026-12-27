"""Stage 1 (Extraction) overlapped pipeline + timeline multimodal fusion.

Extracts raw online/local course recordings & slides into AI-ready lossless corpus
for Stage 2 (Distillation):
  1. Fudan iCourse (``ingest_icourse_course``): 1-ahead AAC-Range audio (3x retry + MP4 fallback) + PPT captures + optional MCP spec
  2. Any Local Video/Audio + PDF/PPTX (``ingest_local_course``): Universal for any university/MOOC!

For every lecture, emits:
  - ``transcripts/*.txt``: clean anchored ``[R###] (HH:MM:SS-HH:MM:SS)`` speech log
  - ``ppt_ocr/*.txt``: deduplicated & animation-collapsed PPT OCR
  - ``aligned/*.md``: **timeline-fused multimodal Markdown** embedding ``[SLIDE k @ HH:MM:SS]``
    inline right next to the spoken ``[R###]`` blocks (with diagram/formula visual-review flags!)
  - ``manifest.json`` (with automatic extraction anomaly checks) + ``<course>_全N讲完整转译稿.zip``
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import time
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from course_distill.accounts import AccountConfig
from course_distill.engines.aligner import (
    align_existing_files,
    build_aligned_markdown,
    format_slide_heading,
    has_transcript_rows,
    parse_ppt_ocr,
)
from course_distill.engines.ocr_fast import (
    courseware_output_names,
    extract_glossary_terms,
    extract_pdf_text_fast,
    extract_pptx_text_fast,
    ocr_slide_images,
)
from course_distill.hardware import HardwareProfile, detect_hardware
from course_distill.mcp_bridge import build_mcp_spec

# A run of failures this long means the login, network or ASR setup is broken, not one lecture.
MAX_CONSECUTIVE_FAILURES = 3

MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4a", ".mp3", ".wav", ".flac", ".aac", ".ogg"}


def fmt_ts(sec: float | int) -> str:
    s = max(0, int(round(float(sec or 0))))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{ss:02d}"


def safe_filename(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", name).strip().strip(".")


def _write_text(path: Path, text: str) -> None:
    """Write via a temp file: an existing output is treated as finished, so never leave half of one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _adopt_renumbered_files(out_dir: Path, lectures: list[dict]) -> None:
    """Rename finished outputs whose lecture number moved, e.g. after a missing replay was added.

    ``sub_id`` identifies a lecture; its position in the course does not.
    """
    for idx, lec in enumerate(lectures, 1):
        sub_id = str(lec["sub_id"])
        for folder, suffix in (("transcripts", ".txt"), ("ppt_ocr", "_ppt.txt"), ("aligned", "_aligned.md")):
            target = out_dir / folder / f"{idx:02d}_{lec.get('date', 'unknown')}_sid{sub_id}{suffix}"
            if target.exists():
                continue
            found = sorted(target.parent.glob(f"*_sid{sub_id}{suffix}"), key=lambda p: p.stat().st_mtime)
            if not found:
                continue
            text = found[-1].read_text(encoding="utf-8")
            _write_text(found[-1], re.sub(r"\A# 第 \d+ 讲", f"# 第 {idx:02d} 讲", text))
            if folder == "transcripts":
                timing = found[-1].with_suffix(".timing.json")
                if timing.is_file():
                    timing.replace(target.with_suffix(".timing.json"))
            found[-1].replace(target)


def _read_manifest(path: Path, *, for_update: bool = False) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (isinstance(data, dict) and isinstance(data.get("lectures"), list)
                and all(isinstance(r, dict) and "idx" in r for r in data["lectures"])):
            return data
        raise ValueError("Invalid manifest format")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as err:
        if for_update:
            raise ValueError(f"Cannot safely update {path}. Restore the manifest or use a new --out.") from err
    return {}


def _run_progress(selected: list[int], processed: list[dict], finalized: bool) -> dict:
    """A checkpoint describes this invocation only, independent of any previous records."""
    return {
        "selected": selected,
        "completed": [r["idx"] for r in processed if not r.get("error")],
        "failed": [r["idx"] for r in processed if r.get("error")],
        "pending": selected[len(processed):],
        "finalized": finalized,
    }


def extraction_status(out_dir: Path) -> dict:
    """Read a small snapshot without disclosing account details, paths or course content."""
    m = _read_manifest(out_dir / "manifest.json")
    if not m:
        return {"checkpoint": "unavailable"}
    return {
        "checkpoint": "available",
        "run": m.get("run"),
        "playable_lectures": m.get("playable_lectures"),
        "stopped_early": m.get("stopped_early", False),
        "failed_lectures": [
            {"idx": r["idx"], "stage": r.get("error_stage"), "error": r["error"]}
            for r in m["lectures"] if r.get("error")
        ],
        "extraction_anomalies": m.get("extraction_anomalies", []),
        "total_elapsed_sec": m.get("total_elapsed_sec"),
    }


def _cached_slides(ppt: Path, previous: dict, cache: Path | None = None) -> list[dict]:
    """Treat OCR text as authoritative, restoring matching diagram paths from older runs."""
    paths = {(s["slide_no"], s["ts"]): s.get("path", "") for s in previous.get("visual_review_slides", [])}
    if cache and cache.is_file():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            paths.update({
                (s["slide_no"], fmt_ts(s["created_sec"])): s["source_path"]
                for s in cached if s.get("source_path")
            })
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass  # A missing or interrupted sidecar must not block a retry.
    slides = parse_ppt_ocr(ppt)
    for slide in slides:
        key = slide["slide_no"], fmt_ts(slide["created_sec"])
        if key in paths:
            slide["source_path"] = paths[key]
    return slides


def _write_transcript_zip(zip_path: Path, records: list[dict]) -> None:
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rec in records:
            p = Path(rec["transcript_file"])
            zf.write(p, arcname=p.name)
    tmp.replace(zip_path)


def create_icourse_client(account: AccountConfig):
    """Authenticate to Fudan iCourse (direct campus or WebVPN auto) and return (vpn, client)."""
    account.apply_env()
    from course_distill.icourse.auth_recovery import initial_authenticated_session
    from course_distill.icourse.media_client import create_media_client
    from course_distill.icourse.webvpn import WebVPNSession

    mode = account.access_mode or "auto"
    if mode == "auto":
        try:
            import requests
            r = requests.get("https://icourse.fudan.edu.cn/", timeout=3, allow_redirects=False)
            mode = "direct" if r.status_code < 500 else "webvpn"
        except Exception:
            mode = "webvpn"

    vpn = initial_authenticated_session(max_attempts=1, factory=partial(WebVPNSession, access_mode=mode))
    client = create_media_client(vpn, access_mode=mode)
    return vpn, client


def _download_ppt_images(client, course_id: str, sub_id: str, out_dir: Path, workers: int = 12) -> list[tuple[int, int, Path]]:
    from course_distill.icourse.icourse import fetch_ppt_image

    out_dir.mkdir(parents=True, exist_ok=True)
    ppt_list = client.get_ppt_list(course_id, sub_id) or []
    if not ppt_list:
        return []

    def _fetch(idx_item: tuple[int, dict]) -> tuple[int, int, Path] | None:
        idx, item = idx_item
        dst = out_dir / f"{idx:03d}.jpg"
        sec = int(item.get("created_sec", 0) or 0)
        if dst.exists() and dst.stat().st_size > 0:
            return (idx, sec, dst)
        raw = fetch_ppt_image(client, item)
        if raw:
            dst.write_bytes(raw)
            return (idx, sec, dst)
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        fetched = [r for r in ex.map(_fetch, enumerate(ppt_list, 1)) if r is not None]
    fetched.sort(key=lambda x: (x[1], x[0]))
    return fetched


def _fetch_audio_pcm(client, course_id: str, sub_id: str, work_dir: Path) -> tuple[Path, dict]:
    from course_distill.icourse.audio_preparation import completed_decode, configure_audio_downloader
    from course_distill.icourse.scheduler import AudioDownloader

    raw_path = work_dir / f"sid{sub_id}.raw"
    meta_path = work_dir / f"sid{sub_id}.audio.json"
    if raw_path.exists() and raw_path.stat().st_size > 0 and meta_path.exists():
        return raw_path, json.loads(meta_path.read_text(encoding="utf-8"))

    dl_dir = work_dir / f"dl_{sub_id}"
    dl_dir.mkdir(parents=True, exist_ok=True)

    last_error: Exception | None = None
    for attempt, mode in enumerate(("aac_auto", "aac_auto", "mp4"), 1):
        for stale in dl_dir.glob("*"):
            try:
                stale.unlink()
            except OSError:
                pass
        media_client = client.fork_for_media()
        dl = AudioDownloader(str(dl_dir), max_concurrent=1, audio_mode=mode)
        configure_audio_downloader(dl, audio_mode=mode)
        try:
            dl.schedule(media_client, course_id, sub_id, preserve_timestamps=True)
            handle = dl.get(sub_id, timeout=180)
            if handle is None:
                raise RuntimeError(f"Audio download failed for {course_id}/{sub_id} ({mode}): {dl.startup_failure(sub_id)}")
            diag = completed_decode(handle, timeout=900)
            Path(handle.path).replace(raw_path)
            meta_path.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
            return raw_path, diag
        except Exception as err:
            last_error = err
            print(f"[Audio] sid={sub_id} attempt {attempt}/3 ({mode}) failed: {err}", flush=True)
            if attempt < 3:
                time.sleep(2)
        finally:
            try:
                dl.release(sub_id)
            except Exception:
                pass
            try:
                media_client.close_media_session()
            except Exception:
                pass

    raise RuntimeError(f"Audio download failed after 3 attempts for {course_id}/{sub_id}: {last_error}") from last_error


def _decode_local_media_to_pcm(media_path: Path) -> np.ndarray:
    """Decode any local audio/video file to 16kHz float32 mono PCM via ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(media_path),
        "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _write_anchored_transcript(
    out_path: Path,
    *,
    lecture_idx: int,
    date: str,
    sub_id: str,
    title: str,
    teacher: str,
    rows: list[dict],
) -> None:
    lines = [f"# 第 {lecture_idx:02d} 讲 | {date} | sub_id={sub_id} | {teacher} | {title}\n"]
    timings = {}
    for i, row in enumerate(rows, 1):
        txt = row.get("text", "").strip()
        if not txt:
            continue
        lines.append(f"[R{i:03d}] ({fmt_ts(row['start'])}-{fmt_ts(row['end'])}) {txt}")
        if row.get("segments"):
            timings[f"R{i:03d}"] = row["segments"]
    if len(lines) == 1:
        raise ValueError("No speech was transcribed")
    timing_path = out_path.with_suffix(".timing.json")
    if timings or timing_path.exists():
        _write_text(timing_path, json.dumps(timings, ensure_ascii=False))
    _write_text(out_path, "\n".join(lines) + "\n")


def _write_ppt_ocr_md(
    out_path: Path,
    *,
    lecture_idx: int,
    date: str,
    sub_id: str,
    title: str,
    slides: list,
) -> list[dict]:
    lines = [f"# 第 {lecture_idx:02d} 讲 PPT OCR | {date} | sub_id={sub_id} | {title}\n"]
    structured: list[dict] = []
    kept = 0
    for sl in slides:
        if sl.status != "done" or (not sl.text.strip() and not sl.diagram_candidate):
            continue
        kept += 1
        structured.append({
            "slide_no": kept,
            "created_sec": int(sl.created_sec or 0),
            "text": sl.text.strip(),
            "diagram_candidate": bool(sl.diagram_candidate),
            "source_path": sl.source_path,
            "revisits": list(sl.revisits),
        })
        lines.append(f"{format_slide_heading(structured[-1])}\n{sl.text.strip()}\n")
    _write_text(out_path, "\n".join(lines))
    return structured


def _extract_courseware_folder(courseware_dir: Path | None, out_dir: Path) -> tuple[list[dict], list[str]]:
    summary: list[dict] = []
    all_texts: list[str] = []
    if not courseware_dir or not Path(courseware_dir).is_dir():
        return summary, all_texts
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(courseware_dir).rglob("*"))
    names = courseware_output_names(files)
    for f in files:
        if f.suffix.lower() == ".pdf":
            pages = extract_pdf_text_fast(f, use_gpu=False)
            out_txt = out_dir / names[f]
            text = "\n\n".join(f"## Page {p['page']} [{p['method']}]\n{p['text']}" for p in pages)
            out_txt.write_text(text, encoding="utf-8")
            all_texts.append(text)
            summary.append({"file": f.name, "pages": len(pages), "output": str(out_txt)})
        elif f.suffix.lower() == ".pptx":
            slides = extract_pptx_text_fast(f)
            out_txt = out_dir / names[f]
            text = "\n\n".join(f"## Slide {s['page']}\n{s['text']}" for s in slides)
            out_txt.write_text(text, encoding="utf-8")
            all_texts.append(text)
            summary.append({"file": f.name, "pages": len(slides), "output": str(out_txt)})
    return summary, all_texts


def _build_asr_engine(engine_name: str, hw: HardwareProfile, language: str | None = None):
    """``language`` is auto | zh | en; None keeps each engine's default. SenseVoice always auto-detects."""
    key = engine_name.lower().strip()
    qwen_language = {None: "Chinese", "auto": None, "zh": "Chinese", "en": "English"}[language]
    if key in ("qwen", "qwen3-asr", "qwen3-asr-1.7b"):
        from course_distill.engines.asr_qwen import FastQwenASR
        return FastQwenASR(model_key="qwen3-asr-1.7b", batch_size=hw.qwen_batch_size, language=qwen_language)
    if key in ("qwen3-asr-0.6b", "qwen-0.6b"):
        from course_distill.engines.asr_qwen import FastQwenASR
        return FastQwenASR(model_key="qwen3-asr-0.6b", batch_size=hw.qwen_batch_size, language=qwen_language)
    if key in ("sensevoice", "sensevoice-onnx", "onnx", "cpu"):
        from course_distill.engines.asr_onnx import FastSenseVoiceONNX
        return FastSenseVoiceONNX()
    if key in ("whisper-turbo", "large-v3-turbo", "whisper-large-v3", "large-v3"):
        from course_distill.engines.asr_whisper import FastWhisperASR
        if importlib.util.find_spec("faster_whisper") is None:
            raise RuntimeError('The Whisper engine is optional. Install it with: uv pip install -e ".[whisper]"')
        return FastWhisperASR(
            model_name=key, batch_size=hw.whisper_batch_size, language=None if language == "auto" else language,
        )
    raise ValueError(
        f"Unsupported ASR engine '{engine_name}'. "
        "Choose: qwen3-asr-1.7b | qwen3-asr-0.6b | sensevoice-onnx | whisper-turbo | whisper-large-v3"
    )


def ingest_icourse_course(
    *,
    account: AccountConfig,
    course_id: str,
    out_dir: Path,
    engine_name: str | None = None,
    lecture_indices: list[int] | None = None,
    keep_raw_audio: bool = False,
    courseware_dir: Path | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Full overlapped ingestion: iCourse lectures -> transcripts + PPT OCR + timeline aligned/*.md + ZIP."""
    hw = detect_hardware()
    chosen_engine = engine_name or hw.recommended_asr_engine

    out_dir = Path(out_dir)
    t_dir = out_dir / "transcripts"
    p_dir = out_dir / "ppt_ocr"
    a_dir = out_dir / "aligned"
    c_dir = out_dir / "courseware_text"
    w_dir = out_dir / "_work"
    for d in (t_dir, p_dir, a_dir, c_dir, w_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(
        f"[HW] {hw.tier} | {hw.gpu_name} ({hw.vram_gb} GB) | CPU {hw.cpu_count}T | "
        f"ASR={chosen_engine} | OCR={hw.ocr_workers}x CPU procs",
        flush=True,
    )
    _vpn, client = create_icourse_client(account)

    detail = client.get_course_detail(course_id)
    course_title = detail.get("title", f"course_{course_id}")
    course_teacher = detail.get("teacher", "")
    all_lectures = sorted(detail.get("lectures", []), key=lambda x: (x.get("date", ""), str(x.get("sub_id", ""))))
    real_lectures = [l for l in all_lectures if l.get("has_playback")]
    skipped_holidays = [l for l in all_lectures if not l.get("has_playback")]
    print(f"[COURSE] {course_title} ({course_teacher}) | {len(real_lectures)} playable lectures ({len(skipped_holidays)} no-playback)", flush=True)

    selected = [
        (idx, lec) for idx, lec in enumerate(real_lectures, 1)
        if lecture_indices is None or idx in lecture_indices
    ]

    if not selected or (lecture_indices is not None and len(selected) != len(set(lecture_indices))):
        raise ValueError(f"Expected playable lecture numbers in 1..{len(real_lectures)}. Check --lectures.")
    manifest_path = out_dir / "manifest.json"
    previous = _read_manifest(manifest_path, for_update=True)
    if previous and str(previous.get("course_id")) != str(course_id):
        raise ValueError("This output directory belongs to a different course. Use a separate --out.")
    _adopt_renumbered_files(out_dir, real_lectures)

    courseware_summary, _cw_texts = _extract_courseware_folder(courseware_dir, c_dir)

    # Prefetch and ASR can fail concurrently on different lectures. Keep their
    # stage and completed work separate without logging signed media URLs.
    partial_records: dict[int, dict] = {idx: {} for idx, _ in selected}

    def prepare_lecture(idx: int, lec: dict) -> dict:
        partial = partial_records[idx]
        partial["error_stage"] = "ppt"
        sub_id = str(lec["sub_id"])
        date = lec.get("date", "unknown")
        title = lec.get("sub_title", "")
        # Keep an existing folder even if the number moved: aligned/*.md links to its images.
        lec_dir = next(iter(sorted(w_dir.glob(f"L*_sid{sub_id}"))), w_dir / f"L{idx:02d}_sid{sub_id}")
        lec_dir.mkdir(parents=True, exist_ok=True)
        tr_path = t_dir / f"{idx:02d}_{date}_sid{sub_id}.txt"
        ppt_path = p_dir / f"{idx:02d}_{date}_sid{sub_id}_ppt.txt"
        aligned_path = a_dir / f"{idx:02d}_{date}_sid{sub_id}_aligned.md"
        slides_path = lec_dir / "slides.json"

        ppt_stats: dict = {"skipped_cached": True}
        structured_slides: list[dict] = []

        if not ppt_path.exists():
            img_items = _download_ppt_images(client, course_id, sub_id, lec_dir / "ppt_imgs", workers=hw.download_workers)
            slides, ppt_stats = ocr_slide_images(
                img_items,
                workers=hw.ocr_workers,
                intra_threads=hw.ocr_intra_threads,
                use_gpu=False,
                collapse_animations=True,
            )
            structured_slides = _write_ppt_ocr_md(
                ppt_path, lecture_idx=idx, date=date, sub_id=sub_id, title=title, slides=slides,
            )
            ppt_stats["kept_slides"] = len(structured_slides)
            _write_text(slides_path, json.dumps(structured_slides, ensure_ascii=False, indent=2))
        else:
            structured_slides = _cached_slides(ppt_path, records.get(sub_id, {}), slides_path)
        if not ppt_stats.get("skipped_cached"):
            partial["ppt_stats"] = ppt_stats
        terms = extract_glossary_terms([s["text"] for s in structured_slides if s["text"]])

        raw_path = None
        audio_diag = {}
        if not has_transcript_rows(tr_path):
            partial["error_stage"] = "audio"
            raw_path, audio_diag = _fetch_audio_pcm(client, course_id, sub_id, lec_dir)

        return {
            "idx": idx,
            "lecture": lec,
            "tr_path": tr_path,
            "ppt_path": ppt_path,
            "aligned_path": aligned_path,
            "structured_slides": structured_slides,
            "raw_path": raw_path,
            "audio_diag": audio_diag,
            "ppt_stats": ppt_stats,
            "terms": terms,
        }

    asr = _build_asr_engine(chosen_engine, hw, language)
    previous_records = {str(rec["sub_id"]): rec for rec in previous.get("lectures", [])}
    records = {}
    if not courseware_dir:
        courseware_summary = previous.get("courseware_extracted") or []
    for idx, lec in enumerate(real_lectures, 1):
        sid = str(lec["sub_id"])
        rec = previous_records.get(sid)
        if rec:
            records[sid] = rec
            stem = f"{idx:02d}_{lec.get('date', 'unknown')}_sid{lec['sub_id']}"
            rec.update(
                idx=idx,
                date=lec.get("date", "unknown"),
                transcript_file=str(t_dir / f"{stem}.txt"),
                ppt_ocr_file=str(p_dir / f"{stem}_ppt.txt"),
                aligned_file=str(a_dir / f"{stem}_aligned.md"),
            )
    t_all = time.monotonic()
    consecutive_failures = 0
    stopped_early = False

    processed = []
    selected_indices = [idx for idx, _ in selected]

    def save_manifest(zip_path: Path | None = None, *, finalized: bool = False) -> dict[str, Any]:
        """Write everything known so far; called after each lecture so a crash loses nothing."""
        lectures = sorted(records.values(), key=lambda r: (r["idx"], r["date"]))
        manifest = {
            "stage": "extraction",
            "run": _run_progress(selected_indices, processed, finalized),
            "source": "fudan_icourse",
            "course_id": str(course_id),
            "course_title": course_title,
            "course_teacher": course_teacher,
            "account": account.name,
            "mcp_bridge": build_mcp_spec(account).to_dict(),
            "hardware": hw.to_dict(),
            "asr_engine": chosen_engine,
            "total_elapsed_sec": round(time.monotonic() - t_all, 1),
            "playable_lectures": len(real_lectures),
            "no_playback_entries": [
                {"date": l.get("date"), "sub_id": str(l.get("sub_id")), "title": l.get("sub_title")}
                for l in skipped_holidays
            ],
            "failed_lectures": [
                {"idx": r["idx"], "date": r["date"], "sub_id": r["sub_id"], "error": r["error"]}
                for r in lectures if r.get("error")
            ],
            "stopped_early": stopped_early,
            "extraction_anomalies": [
                {"idx": r["idx"], "date": r["date"], "flags": r["anomalies"]}
                for r in lectures if r.get("anomalies")
            ],
            "courseware_extracted": courseware_summary,
            "transcript_zip": str(zip_path or ""),
            "lectures": lectures,
        }
        _write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
        return manifest

    def process_lecture(idx: int, lec: dict, prep: dict) -> dict:
        sub_id = str(lec["sub_id"])
        date = lec.get("date", "unknown")
        title = lec.get("sub_title", "")
        teacher = lec.get("lecturer_name", "") or course_teacher
        tr_path: Path = prep["tr_path"]
        ppt_path: Path = prep["ppt_path"]
        aligned_path: Path = prep["aligned_path"]

        # Outputs reused from an earlier run keep the statistics recorded back then.
        previous = records.get(sub_id, {})
        ppt_stats = prep["ppt_stats"]
        if ppt_stats.get("skipped_cached"):
            ppt_stats = {**previous.get("ppt_stats", {}), "skipped_cached": True}
        asr_stats: dict = {**previous.get("asr_stats", {}), "skipped_cached": True}
        align_stats: dict = previous.get("align_stats", {})

        if prep["raw_path"] is not None:
            partial_records[idx]["error_stage"] = "asr"
            samples = np.fromfile(str(prep["raw_path"]), dtype=np.float32)
            print(
                f"[L{idx:02d}] ASR start ({len(samples)/16000:.0f}s audio, {len(prep['terms'])} PPT terms)...",
                flush=True,
            )
            rows, asr_stats = asr.transcribe_pcm(samples, terms=prep["terms"])
            _write_anchored_transcript(
                tr_path, lecture_idx=idx, date=date, sub_id=sub_id, title=title, teacher=teacher, rows=rows,
            )
            partial_records[idx].update(asr_stats=asr_stats, error_stage="align")
            md, align_stats = build_aligned_markdown(
                lecture_idx=idx, date=date, sub_id=sub_id, title=title, teacher=teacher,
                rows=rows, slides=prep["structured_slides"],
            )
            _write_text(aligned_path, md)
            print(
                f"[L{idx:02d}] Done: {asr_stats['blocks']} rows in {asr_stats['elapsed_sec']}s "
                f"({asr_stats['speed_x']}x RT) | aligned {align_stats.get('slides_embedded', 0)} slides",
                flush=True,
            )
            if not keep_raw_audio:
                prep["raw_path"].unlink(missing_ok=True)
        else:
            if not aligned_path.exists() or not prep["ppt_stats"].get("skipped_cached") or previous.get("error"):
                partial_records[idx]["error_stage"] = "align"
                align_stats = align_existing_files(tr_path, ppt_path, aligned_path, slides=prep["structured_slides"])
            print(f"[L{idx:02d}] Transcript cached: {tr_path.name}", flush=True)

        diagram_slides = [
            {"slide_no": s["slide_no"], "ts": fmt_ts(s["created_sec"]), "path": s.get("source_path", "")}
            for s in prep["structured_slides"]
            if s.get("diagram_candidate")
        ]
        anomalies: list[str] = []
        if len(prep["structured_slides"]) <= 2:
            anomalies.append("no_or_low_ppt_capture")
        audio_sec = asr_stats.get("audio_sec")
        if isinstance(audio_sec, (int, float)) and audio_sec < 600:
            anomalies.append("short_audio_under_10min")
        return {
            "idx": idx,
            "date": date,
            "sub_id": sub_id,
            "title": title,
            "listed_teacher": teacher,
            "transcript_file": str(tr_path),
            "ppt_ocr_file": str(ppt_path),
            "aligned_file": str(aligned_path),
            "ppt_stats": ppt_stats,
            "asr_stats": asr_stats,
            "align_stats": align_stats,
            "anomalies": anomalies,
            "visual_review_slides": diagram_slides,
            "glossary_terms": prep["terms"][:15],
        }

    save_manifest()
    with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
        futures: dict[int, Future] = {}

        for pos, (idx, lec) in enumerate(selected):
            # At the failure threshold, wait for this result before starting another download.
            if idx not in futures:
                futures[idx] = prefetch_pool.submit(prepare_lecture, idx, lec)
            if pos + 1 < len(selected) and consecutive_failures + 1 < MAX_CONSECUTIVE_FAILURES:
                next_idx, next_lec = selected[pos + 1]
                futures[next_idx] = prefetch_pool.submit(prepare_lecture, next_idx, next_lec)

            try:
                record = process_lecture(idx, lec, futures.pop(idx).result())
                consecutive_failures = 0
            except Exception as err:
                consecutive_failures += 1
                partial = partial_records[idx]
                print(f"[L{idx:02d}] FAILED at {partial.get('error_stage')}: {type(err).__name__}", flush=True)
                stem = f"{idx:02d}_{lec.get('date', 'unknown')}_sid{lec['sub_id']}"
                record = {
                    **records.get(str(lec["sub_id"]), {}),
                    **partial,
                    "idx": idx,
                    "date": lec.get("date", "unknown"),
                    "sub_id": str(lec["sub_id"]),
                    "title": lec.get("sub_title", ""),
                    "listed_teacher": lec.get("lecturer_name", "") or course_teacher,
                    "transcript_file": str(t_dir / f"{stem}.txt"),
                    "ppt_ocr_file": str(p_dir / f"{stem}_ppt.txt"),
                    "aligned_file": str(a_dir / f"{stem}_aligned.md"),
                    "error": type(err).__name__,  # exception text can include signed URLs
                    "anomalies": ["extraction_failed"],
                }
                record.setdefault("visual_review_slides", [])
            records[record["sub_id"]] = record
            processed.append(record)
            stopped_early = consecutive_failures >= MAX_CONSECUTIVE_FAILURES and pos + 1 < len(selected)
            save_manifest()
            if stopped_early:
                print(f"[STOP] {consecutive_failures} lectures failed in a row; check login, network and ASR setup.", flush=True)
                break

    asr.unload()

    # An incremental run also packages earlier lectures. A missing transcript
    # outside the selection must not silently become a successful, shorter ZIP.
    finished = []
    for r in sorted(records.values(), key=lambda r: (r["idx"], r["date"])):
        if r.get("error"):
            continue
        if has_transcript_rows(Path(r["transcript_file"])):
            finished.append(r)
        else:
            r.update(error="MissingTranscript", error_stage="archive")
            r.setdefault("anomalies", []).append("extraction_failed")
    zip_path = None
    if finished:
        zip_path = out_dir / f"{safe_filename(course_title)}_全{len(finished)}讲完整转译稿.zip"
        _write_transcript_zip(zip_path, finished)
    manifest = save_manifest(zip_path, finalized=True)
    failed = manifest["failed_lectures"]
    if failed:
        print(f"[WARN] Unresolved lecture(s): {[f['idx'] for f in failed]}. Check status before retrying.", flush=True)
    print(f"[DONE] Manifest: {manifest_path} | Aligned dir: {a_dir} | ZIP: {zip_path}", flush=True)
    return manifest


def ingest_local_course(
    *,
    media_dir: Path,
    out_dir: Path,
    course_title: str = "LocalCourse",
    slides_dir: Path | None = None,
    engine_name: str | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Universal source-agnostic ingestion for ANY local video/audio recordings + PDF/PPTX slides."""
    hw = detect_hardware()
    chosen_engine = engine_name or hw.recommended_asr_engine

    out_dir = Path(out_dir)
    t_dir = out_dir / "transcripts"
    c_dir = out_dir / "courseware_text"
    for d in (t_dir, c_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    previous = _read_manifest(manifest_path, for_update=True)
    if previous and previous.get("source") != "local_media":
        raise ValueError("This output directory belongs to an online course. Use a separate --out.")
    previous_by_file = {r["source_file"]: r for r in previous.get("lectures", [])}
    courseware_summary, cw_texts = _extract_courseware_folder(slides_dir, c_dir)
    global_terms = extract_glossary_terms(cw_texts, max_terms=30) if cw_texts else []

    media_src = Path(media_dir)
    files = (
        [media_src]
        if media_src.is_file()
        else sorted(f for f in media_src.rglob("*") if f.is_file() and f.suffix.lower() in MEDIA_EXTS)
    )
    if not files:
        raise FileNotFoundError(f"No supported audio/video files found in {media_src}")

    print(
        f"[LOCAL] {course_title} | {len(files)} media files | {len(courseware_summary)} slide files | "
        f"HW={hw.tier} | ASR={chosen_engine}",
        flush=True,
    )
    asr = _build_asr_engine(chosen_engine, hw, language)
    records = []
    t_all = time.monotonic()
    indices = list(range(1, len(files) + 1))
    manifest = {
        "source": "local_media",
        "course_title": course_title,
        "hardware": hw.to_dict(),
        "asr_engine": chosen_engine,
        "courseware_extracted": courseware_summary,
        "glossary_terms": global_terms[:15],
    }

    def save_manifest(zip_path: Path | None = None, *, finalized: bool = False) -> None:
        # Preserve stats for later files if this retry is interrupted midway.
        pending = [
            previous_by_file[str(mf)] for idx, mf in enumerate(files, 1)
            if idx > len(records) and previous_by_file.get(str(mf), {}).get("idx") == idx
        ]
        manifest.update(
            lectures=records + pending,
            run=_run_progress(indices, records, finalized),
            total_elapsed_sec=round(time.monotonic() - t_all, 1),
            transcript_zip=str(zip_path or ""),
            failed_lectures=[
                {"idx": r["idx"], "source_file": r["source_file"], "error": r["error"]}
                for r in records + pending if r.get("error")
            ],
        )
        _write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))

    save_manifest()
    for idx, mf in enumerate(files, 1):
        tr_path = t_dir / f"{idx:02d}_{safe_filename(mf.stem)}.txt"
        old = previous_by_file.get(str(mf), {})
        asr_stats: dict = {**old.get("asr_stats", {}), "skipped_cached": True}
        record = {"idx": idx, "source_file": str(mf), "transcript_file": str(tr_path)}
        stage = "decode"
        try:
            stat = mf.stat()
            fingerprint = {"path": str(mf.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            record["source_fingerprint"] = fingerprint
            # Identical stems and positions do not identify a recording. For legacy
            # manifests, reuse only a matching file older than its transcript.
            cached = (
                old.get("idx") == idx and not old.get("error")
                and Path(old.get("transcript_file", "")).name == tr_path.name
                and has_transcript_rows(tr_path)
                and (old["source_fingerprint"] == fingerprint if "source_fingerprint" in old
                     else stat.st_mtime_ns <= tr_path.stat().st_mtime_ns)
            )
            if not cached:
                samples = _decode_local_media_to_pcm(mf)
                stage = "asr"
                print(f"[L{idx:02d}] Transcribing {mf.name} ({len(samples)/16000:.0f}s)...", flush=True)
                rows, asr_stats = asr.transcribe_pcm(samples, terms=global_terms)
                _write_anchored_transcript(
                    tr_path, lecture_idx=idx, date="local", sub_id=f"local{idx:02d}",
                    title=mf.stem, teacher="Instructor", rows=rows,
                )
                print(f"[L{idx:02d}] Done: {asr_stats['blocks']} rows in {asr_stats['elapsed_sec']}s ({asr_stats['speed_x']}x RT)", flush=True)
        except Exception as err:
            print(f"[L{idx:02d}] FAILED, continuing: {mf.name}: {type(err).__name__}: {err}", flush=True)
            record["error"] = type(err).__name__
            record["error_stage"] = stage
        record["asr_stats"] = asr_stats if "error" not in record else {}
        records.append(record)
        save_manifest()

    asr.unload()
    finished = [r for r in records if not r.get("error") and Path(r["transcript_file"]).is_file()]
    zip_path = None
    if finished:
        zip_path = out_dir / f"{safe_filename(course_title)}_全{len(finished)}讲完整转译稿.zip"
        _write_transcript_zip(zip_path, finished)

    save_manifest(zip_path, finalized=True)
    return manifest


def align_course_dir(transcripts_dir: Path, ppt_ocr_dir: Path, out_dir: Path) -> list[dict]:
    """Batch-align an existing directory of anchored transcripts and PPT OCR dumps into aligned/*.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    manifest = _read_manifest(Path(ppt_ocr_dir).parent / "manifest.json")
    previous = {Path(r["ppt_ocr_file"]).name: r for r in manifest.get("lectures", []) if r.get("ppt_ocr_file")}
    for tr in sorted(Path(transcripts_dir).glob("*.txt")):
        ppt = Path(ppt_ocr_dir) / f"{tr.stem}_ppt.txt"
        dst = out_dir / f"{tr.stem}_aligned.md"
        slides = _cached_slides(ppt, previous[ppt.name]) if ppt.name in previous else None
        stats = align_existing_files(tr, ppt, dst, slides=slides)
        summary.append({"transcript": tr.name, "aligned": str(dst), **stats})
    return summary
