"""Timeline multimodal aligner: fuse PPT slide flips inline with [R###] transcript rows.

Solves the classic lecture-comprehension ambiguity: when an instructor says
"看这一页中间这个表，考试一定考", the AI immediately sees the exact slide OCR
anchored at that timestamp right next to the spoken [R###] block.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any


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

    A slide with ``created_sec`` is inserted immediately before the first [R###]
    row whose ``start`` is >= ``created_sec`` (with a +12s lead window so a slide
    flipped a few seconds into a block is shown right above the commentary about it).
    Remaining slides after the last spoken block are appended at the end.
    """
    header = (
        f"# 第 {lecture_idx:02d} 讲（时间轴多模态融合稿） | {date} | sub_id={sub_id} | {teacher} | {title}\n\n"
        f"> 说明：本文件将课堂 PPT 翻页 OCR 按精确时间戳自动嵌入老师口述 `[R###]` 段落之间，"
        f"便于 AI 直接理解老师说的「这一页 / 这个表 / 这张图」所指内容。\n"
    )

    clean_slides = sorted(
        [s for s in slides if (s.get("text") or "").strip() or s.get("diagram_candidate")],
        key=lambda s: (int(s.get("created_sec", 0) or 0), int(s.get("slide_no", 0) or 0)),
    )
    for i, s in enumerate(clean_slides, 1):
        s.setdefault("slide_no", i)

    out_blocks: list[str] = [header]
    s_ptr = 0
    n_slides = len(clean_slides)
    lead_window_sec = 12.0
    row_count = 0

    for i, row in enumerate(rows, 1):
        txt = (row.get("text") or "").strip()
        if not txt:
            continue
        row_count += 1
        r_start = float(row.get("start", 0.0))
        r_end = float(row.get("end", r_start))

        # Emit slides that appeared before this spoken block (or right as it started)
        while s_ptr < n_slides and float(clean_slides[s_ptr].get("created_sec", 0)) <= r_start + lead_window_sec:
            out_blocks.append(_format_slide_block(clean_slides[s_ptr]))
            s_ptr += 1

        out_blocks.append(f"[R{i:03d}] ({_fmt_ts(r_start)}-{_fmt_ts(r_end)}) {txt}")

        # Emit any mid-block slide flips right after the block so chronological flow stays obvious
        mid_flips: list[dict[str, Any]] = []
        next_start = float(rows[i]["start"]) if i < len(rows) else r_end + 1.0
        cutoff = min(r_end, next_start)
        while s_ptr < n_slides and float(clean_slides[s_ptr].get("created_sec", 0)) <= cutoff:
            mid_flips.append(clean_slides[s_ptr])
            s_ptr += 1
        for mf in mid_flips:
            out_blocks.append(_format_slide_block(mf))

    while s_ptr < n_slides:
        out_blocks.append(_format_slide_block(clean_slides[s_ptr]))
        s_ptr += 1

    content = "\n\n".join(out_blocks) + "\n"
    stats = {
        "rows": row_count,
        "slides_embedded": n_slides,
        "diagram_candidates": sum(1 for s in clean_slides if s.get("diagram_candidate")),
    }
    return content, stats


_ROW_RE = re.compile(r"^\[R(\d+)\]\s*\((\d{2}:\d{2}:\d{2})-(\d{2}:\d{2}:\d{2})\)\s*(.+)$")
_SLIDE_RE = re.compile(r"^##\s*Slide\s*(\d+)\s*\((\d{2}:\d{2}:\d{2})\)\s*$")


def align_existing_files(
    transcript_path: Path | str,
    ppt_ocr_path: Path | str,
    out_path: Path | str,
) -> dict[str, int]:
    """Post-hoc align an already-generated anchored transcript .txt and PPT OCR .txt."""
    tr_lines = Path(transcript_path).read_text(encoding="utf-8").splitlines()
    header_line = tr_lines[0] if tr_lines else ""
    parts = [p.strip() for p in header_line.lstrip("# ").split("|")]
    idx_m = re.search(r"\d+", parts[0]) if parts else None
    lecture_idx = int(idx_m.group(0)) if idx_m else 1
    date = parts[1] if len(parts) > 1 else ""
    sub_id = parts[2].replace("sub_id=", "").strip() if len(parts) > 2 else ""
    title = parts[-1] if len(parts) > 3 else ""
    teacher = parts[3] if len(parts) > 4 else ""

    rows: list[dict[str, Any]] = []
    for ln in tr_lines[1:]:
        m = _ROW_RE.match(ln.strip())
        if m:
            rows.append({
                "start": float(_parse_ts(m.group(2))),
                "end": float(_parse_ts(m.group(3))),
                "text": m.group(4).strip(),
            })

    slides: list[dict[str, Any]] = []
    if Path(ppt_ocr_path).is_file():
        cur: dict[str, Any] | None = None
        buf: list[str] = []
        for ln in Path(ppt_ocr_path).read_text(encoding="utf-8").splitlines():
            m = _SLIDE_RE.match(ln.strip())
            if m:
                if cur is not None:
                    cur["text"] = "\n".join(buf).strip()
                    slides.append(cur)
                cur = {"slide_no": int(m.group(1)), "created_sec": _parse_ts(m.group(2)), "text": ""}
                buf = []
            elif cur is not None:
                buf.append(ln)
        if cur is not None:
            cur["text"] = "\n".join(buf).strip()
            slides.append(cur)

    # Apply progressive animation subset dedup on existing OCR dumps too!
    if slides:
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
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(md, encoding="utf-8")
    return stats
