"""Timeline multimodal aligner: fuse PPT slide flips inline with [R###] transcript rows.

Solves the classic lecture-comprehension ambiguity: when an instructor says
"看这一页中间这个表，考试一定考", the AI immediately sees the exact slide OCR
anchored at that timestamp right next to the spoken [R###] block.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from course_distill.engines.rows import join_speech


def _fmt_ts(sec: float | int) -> str:
    s = max(0, int(round(float(sec or 0))))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{ss:02d}"


def _parse_ts(ts: str) -> int:
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return int(parts[0])


def _format_slide_block(slide: dict[str, Any]) -> str:
    sno = slide.get("slide_no", "?")
    ts = _fmt_ts(slide.get("created_sec", 0))
    text = (slide.get("text") or "").strip()
    first_line = text.splitlines()[0][:60] if text else "(无文字/图示页)"
    flag = " 🖼️[图示/公式密集页，可视觉复核]" if slide.get("diagram_candidate") else ""
    lines = [f"> **[SLIDE {sno:02d} @ {ts}]** {first_line}{flag}"]
    if text:
        for ln in text.splitlines():
            ln = ln.strip()
            if ln:
                lines.append(f"> {ln}")
    if slide.get("diagram_candidate") and slide.get("source_path"):
        lines.append(f"> *(原图路径: `{slide['source_path']}`)*")
    return "\n".join(lines)


def _format_revisit(slide: dict[str, Any], sec: int) -> str:
    text = (slide.get("text") or "").strip()
    first_line = text.splitlines()[0][:60] if text else "(无文字/图示页)"
    return (
        f"> **[SLIDE {slide.get('slide_no', 0):02d} @ {_fmt_ts(sec)}]** ↩ 翻回此页"
        f"（内容见 {_fmt_ts(slide.get('created_sec', 0))}）：{first_line}"
    )


def _row_segments(row: dict[str, Any], text: str) -> list[dict[str, Any]]:
    """Return the row's timed clips, or the whole row when it carries no usable timing."""
    whole = [{"start": float(row["start"]), "end": float(row["end"]), "text": text}]
    kept: list[dict[str, Any]] = []
    rest = text
    # Overlap dedup may have trimmed the start of the row, so match from the end.
    for seg in reversed(row.get("segments") or []):
        if not rest:
            break
        if rest.endswith(seg["text"]):
            kept.insert(0, seg)
            rest = rest[: -len(seg["text"])].rstrip()
        elif seg["text"].endswith(rest):
            kept.insert(0, {**seg, "text": rest})
            rest = ""
        else:
            return whole
    return kept if kept and not rest else whole


def build_aligned_markdown(
    *,
    lecture_idx: int,
    date: str,
    sub_id: str,
    title: str,
    teacher: str,
    rows: list[dict[str, Any]],
    slides: list[dict[str, Any]],
) -> tuple[str, dict[str, int]]:
    """Interleave chronologically sorted PPT slides with [R###] speech blocks.

    A slide is shown right above the speech it was on screen for. Rows that carry
    ``segments`` (<=30s clips) are split at the flip, and every part keeps the row's
    [R###] number so citations still match the transcript. Rows without segments
    stay whole, with the slide above them. A flip in the last seconds of a span
    belongs to what follows. Slides after the last spoken block go at the end.
    """
    header = (
        f"# 第 {lecture_idx:02d} 讲（时间轴多模态融合稿） | {date} | sub_id={sub_id} | {teacher} | {title}\n\n"
        f"> 说明：本文件将课堂 PPT 翻页 OCR 按精确时间戳自动嵌入老师口述 `[R###]` 段落之间，"
        f"便于 AI 直接理解老师说的「这一页 / 这个表 / 这张图」所指内容。"
        f"有切片时间时按靠近翻页的切片边界拆段，保留原 `[R###]` 编号。无切片时间时按整段对齐。\n"
    )

    clean_slides = sorted(
        [s for s in slides if (s.get("text") or "").strip() or s.get("diagram_candidate")],
        key=lambda s: (int(s.get("created_sec", 0) or 0), int(s.get("slide_no", 0) or 0)),
    )
    for i, s in enumerate(clean_slides, 1):
        s.setdefault("slide_no", i)

    events: list[tuple[float, str]] = []
    n_revisits = 0
    for s in clean_slides:
        events.append((float(s.get("created_sec", 0) or 0), _format_slide_block(s)))
        for sec in s.get("revisits") or []:
            events.append((float(sec), _format_revisit(s, sec)))
            n_revisits += 1
    events.sort(key=lambda e: e[0])

    out_blocks: list[str] = [header]
    ptr = 0
    tail_window_sec = 12.0
    row_count = 0

    for i, row in enumerate(rows, 1):
        txt = (row.get("text") or "").strip()
        if not txt:
            continue
        row_count += 1
        anchor = row.get("anchor", f"R{i:03d}")
        r_start = float(row.get("start", 0.0))
        r_end = float(row.get("end", r_start))

        part_start = r_start
        part: list[str] = []
        for seg in _row_segments({**row, "start": r_start, "end": r_end}, txt):
            cutoff = seg["end"] - min(tail_window_sec, (seg["end"] - seg["start"]) / 2)
            if ptr < len(events) and events[ptr][0] <= cutoff:
                if part:
                    out_blocks.append(
                        f"[{anchor}] ({_fmt_ts(part_start)}-{_fmt_ts(seg['start'])}) {join_speech(part)}"
                    )
                    part_start, part = seg["start"], []
                while ptr < len(events) and events[ptr][0] <= cutoff:
                    out_blocks.append(events[ptr][1])
                    ptr += 1
            part.append(seg["text"])
        out_blocks.append(f"[{anchor}] ({_fmt_ts(part_start)}-{_fmt_ts(r_end)}) {join_speech(part)}")

    out_blocks.extend(block for _sec, block in events[ptr:])

    content = "\n\n".join(out_blocks) + "\n"
    stats = {
        "rows": row_count,
        "slides_embedded": len(clean_slides),
        "slide_revisits": n_revisits,
        "diagram_candidates": sum(1 for s in clean_slides if s.get("diagram_candidate")),
    }
    return content, stats


_ROW_RE = re.compile(r"^\[R(\d+)\]\s*\((\d{2}:\d{2}:\d{2})-(\d{2}:\d{2}:\d{2})\)\s*(.+)$")
_SLIDE_RE = re.compile(
    r"^##\s*Slide\s*(\d+)\s*\((\d{2}:\d{2}:\d{2})\)"
    r"\s*(\[DIAGRAM\])?\s*(?:\[REVISITED ([\d:, ]+)\])?\s*$"
)


def format_slide_heading(slide: dict[str, Any]) -> str:
    """Heading of one slide in ``ppt_ocr/*.txt``; ``parse_ppt_ocr`` reads it back."""
    heading = f"## Slide {slide['slide_no']} ({_fmt_ts(slide['created_sec'])})"
    if slide.get("diagram_candidate"):
        heading += " [DIAGRAM]"
    if slide.get("revisits"):
        heading += f" [REVISITED {', '.join(_fmt_ts(s) for s in slide['revisits'])}]"
    return heading


def parse_ppt_ocr(ppt_ocr_path: Path | str) -> list[dict[str, Any]]:
    """Read ``ppt_ocr/*.txt`` back into structured slides."""
    slides: list[dict[str, Any]] = []
    if not Path(ppt_ocr_path).is_file():
        return slides
    buf: list[str] = []
    for ln in Path(ppt_ocr_path).read_text(encoding="utf-8").splitlines():
        m = _SLIDE_RE.match(ln.strip())
        if m:
            if slides:
                slides[-1]["text"] = "\n".join(buf).strip()
            slides.append({
                "slide_no": int(m.group(1)),
                "created_sec": _parse_ts(m.group(2)),
                "text": "",
                "diagram_candidate": bool(m.group(3)),
                "revisits": [_parse_ts(t) for t in (m.group(4) or "").split(",") if t.strip()],
            })
            buf = []
        else:
            buf.append(ln)
    if slides:
        slides[-1]["text"] = "\n".join(buf).strip()
    return slides


def has_transcript_rows(path: Path) -> bool:
    """Older or interrupted runs can leave a header-only transcript."""
    if not path.is_file():
        return False
    with path.open(encoding="utf-8-sig") as stream:
        return any(_ROW_RE.match(line.strip()) for line in stream)


def _read_timings(transcript: Path) -> dict:
    try:
        data = json.loads(transcript.with_suffix(".timing.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _matching_segments(segments: list, start: int, end: int) -> list:
    # Optional cache. Text edits are checked separately by _row_segments.
    try:
        if isinstance(segments, list) and all(
            isinstance(s["text"], str) and s["text"] and start - 0.5 <= s["start"] <= s["end"] <= end + 0.5
            for s in segments
        ):
            return segments
    except (KeyError, TypeError):
        pass
    return []


def align_existing_files(
    transcript_path: Path | str,
    ppt_ocr_path: Path | str,
    out_path: Path | str,
    *,
    slides: list[dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Post-hoc align an already-generated anchored transcript .txt and PPT OCR .txt."""
    tr_lines = Path(transcript_path).read_text(encoding="utf-8-sig").splitlines()
    header_line = tr_lines[0] if tr_lines and tr_lines[0].startswith("#") else ""
    parts = [p.strip() for p in header_line.lstrip("# ").split("|")]
    idx_m = re.search(r"\d+", parts[0]) if parts else None
    lecture_idx = int(idx_m.group(0)) if idx_m else 1
    date = parts[1] if len(parts) > 1 else ""
    sub_id = parts[2].replace("sub_id=", "").strip() if len(parts) > 2 else ""
    title = parts[-1] if len(parts) > 3 else ""
    teacher = parts[3] if len(parts) > 4 else ""

    timings = _read_timings(Path(transcript_path))
    rows: list[dict[str, Any]] = []
    for ln in tr_lines:
        m = _ROW_RE.match(ln.strip())
        if m:
            anchor = "R" + m.group(1)
            start, end = _parse_ts(m.group(2)), _parse_ts(m.group(3))
            rows.append({
                "anchor": anchor,
                "start": start,
                "end": end,
                "segments": _matching_segments(timings.get(anchor, []), start, end),
                "text": m.group(4).strip(),
            })
        elif rows and ln.strip():
            rows[-1]["text"] += "\n" + ln.strip()

    if not rows:
        raise ValueError(f"No anchored speech found in {transcript_path}")

    if slides is None:
        slides = parse_ppt_ocr(ppt_ocr_path)

        # Our OCR writer has already collapsed animations. A second pass can
        # drop distinct diagrams, their original numbers and revisit markers.
        if slides:
            with Path(ppt_ocr_path).open(encoding="utf-8") as src:
                generated = "讲 PPT OCR |" in src.readline()
            if not generated:
                from course_distill.engines.ppt_dedup import dedup_text_subset
                slides = dedup_text_subset(slides)

    md, stats = build_aligned_markdown(
        lecture_idx=lecture_idx,
        date=date,
        sub_id=sub_id,
        title=title,
        teacher=teacher,
        rows=rows,
        slides=slides,
    )
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_text(md, encoding="utf-8")
    tmp.replace(dst)
    return stats
