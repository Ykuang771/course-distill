"""Tiered high-speed document & slide OCR engine for Course_Distill.

Tier 0 (<0.1s): Native text extraction for PDF (PyMuPDF) and PPTX (python-pptx).
Tier 1 (Zero-VRAM parallel): MD5 + garbage-catalog + dHash dedup -> smart downscale (1280px)
       -> multi-process CPU RapidOCR -> progressive animation ``dedup_text_subset``
       -> automatic diagram/formula slide flagging for selective AI vision review.
Tier 1b (Standalone GPU burst): CUDA RapidOCR when GPU is idle.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from course_distill.engines.ppt_dedup import (
    clean_ppt_text,
    collapse_text_subset,
    compute_dhash,
    dedup_dhash,
    is_invalid_page,
    match_garbage,
)
from course_distill.hardware import add_cuda_dll_dirs


@dataclass
class SlideOCRResult:
    index: int
    created_sec: int
    text: str
    status: str  # done | dedup_dropped | subset_dropped | invalid | failed
    source_path: str = ""
    diagram_candidate: bool = False
    revisits: list[int] = field(default_factory=list)  # later times this slide was shown again


_WORKER_OCR = None


def _init_cpu_worker(intra_threads: int) -> None:
    global _WORKER_OCR
    os.environ["OMP_NUM_THREADS"] = str(intra_threads)
    from rapidocr_onnxruntime import RapidOCR
    _WORKER_OCR = RapidOCR(intra_op_num_threads=intra_threads, inter_op_num_threads=1)


def _load_and_prep_image(img_path: str, max_width: int = 1280) -> tuple[np.ndarray, float]:
    """Load image, downscale 1080p/4K slides to max_width for ~1.6x faster OCR, compute edge density."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        if rgb.width > max_width:
            ratio = max_width / float(rgb.width)
            rgb = rgb.resize((max_width, max(1, int(round(rgb.height * ratio)))), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb)
    # Fast Sobel-like gradient proxy on grayscale downsampled 160x90 to detect dense diagrams/circuits
    gray = arr[::8, ::8].mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float(((gx > 18).mean() + (gy > 18).mean()) * 0.5)
    return arr, edge_density


def _is_diagram_candidate(text: str, edge_density: float) -> bool:
    """Flag low-text / high-visual-complexity slides (circuits, Karnaugh maps, metabolic pathways, charts)."""
    n_chars = len(re.sub(r"\s+", "", text))
    # Very sparse OCR text but meaningful visual structure -> likely diagram/formula/handwriting
    if n_chars < 90 and edge_density >= 0.045:
        return True
    # High structural density with moderate text (e.g., dense pathway/circuit with labels)
    if n_chars < 220 and edge_density >= 0.11:
        return True
    return False


def _cpu_ocr_task(item: tuple[int, int, str]) -> tuple[int, int, str, str, bool]:
    idx, created_sec, img_path = item
    try:
        arr, edge_density = _load_and_prep_image(img_path)
        res, _ = _WORKER_OCR(arr)
        raw_text = "\n".join(str(r[1]).strip() for r in (res or []) if len(r) > 1 and str(r[1]).strip())
        cleaned = clean_ppt_text(raw_text)
        diag = _is_diagram_candidate(cleaned, edge_density)
        if not cleaned:
            if diag:
                return idx, created_sec, "", "done", True
            return idx, created_sec, "", "invalid", False
        if is_invalid_page(cleaned):
            return idx, created_sec, "", "invalid", False
        return idx, created_sec, cleaned, "done", diag
    except Exception:
        return idx, created_sec, "", "failed", False


def deduplicate_slide_images(
    items: list[tuple[int, int, Path]],
    *,
    dhash_threshold: int = 4,
) -> tuple[list[tuple[int, int, Path]], int, list[tuple[int, int]]]:
    """Deduplicate chronologically ordered slide images via MD5 + garbage catalog + pairwise dHash.

    Returns ``(survivors, dropped count, shown)``. ``shown`` lists every non-garbage
    capture as ``(created_sec, index of the surviving slide it shows)``.
    """
    unique_items: list[tuple[int, int, Path]] = []
    hashes: list[str | None] = []
    seen_md5: dict[str, int] = {}
    captures: list[tuple[int, int]] = []  # (created_sec, position in unique_items)
    dropped = 0

    for idx, created_sec, path in items:
        try:
            raw = path.read_bytes()
        except OSError:
            dropped += 1
            continue
        md5 = hashlib.md5(raw).hexdigest()
        if md5 in seen_md5:
            dropped += 1
            captures.append((created_sec, seen_md5[md5]))
            continue
        seen_md5[md5] = len(unique_items)
        captures.append((created_sec, len(unique_items)))
        unique_items.append((idx, created_sec, path))
        hashes.append(compute_dhash(raw))

    if not unique_items:
        return [], dropped, []

    garbage_idx = set(match_garbage(hashes))
    kept_after_garbage = [i for i in range(len(unique_items)) if i not in garbage_idx]
    dropped += len(garbage_idx)

    if not kept_after_garbage:
        return [], dropped, []

    sub_hashes = [hashes[i] for i in kept_after_garbage]
    dup_rel = dedup_dhash(sub_hashes, threshold=dhash_threshold)
    dropped += len(dup_rel)

    survivors = [
        unique_items[kept_after_garbage[rel_i]]
        for rel_i in range(len(kept_after_garbage))
        if rel_i not in dup_rel
    ]
    shows = {
        pos: unique_items[kept_after_garbage[dup_rel.get(rel_i, rel_i)]][0]
        for rel_i, pos in enumerate(kept_after_garbage)
    }
    shown = [(sec, shows[pos]) for sec, pos in captures if pos in shows]
    return survivors, dropped, shown


def _record_revisits(
    results: list[SlideOCRResult],
    shown: list[tuple[int, int]],
    merged_into: dict[int, int],
) -> None:
    """Note on each kept slide when the instructor came back to it after showing another one."""
    kept = {r.index: r for r in results if r.status == "done"}
    current: int | None = None
    seen: set[int] = set()
    for sec, idx in shown:
        idx = merged_into.get(idx, idx)
        if idx not in kept:
            continue
        if idx != current and idx in seen and sec > kept[idx].created_sec:
            kept[idx].revisits.append(int(sec))
        seen.add(idx)
        current = idx


def ocr_slide_images(
    items: list[tuple[int, int, Path]],
    *,
    workers: int = 8,
    intra_threads: int = 2,
    use_gpu: bool = False,
    dhash_threshold: int = 4,
    collapse_animations: bool = True,
) -> tuple[list[SlideOCRResult], dict]:
    """Deduplicate, OCR, collapse animation builds, and flag diagram/formula slides."""
    survivors, dedup_dropped, shown = deduplicate_slide_images(items, dhash_threshold=dhash_threshold)
    results: list[SlideOCRResult] = []
    done = invalid = failed = 0

    if not survivors:
        return [], {
            "total": len(items),
            "unique": 0,
            "dedup_dropped": dedup_dropped,
            "subset_dropped": 0,
            "done": 0,
            "diagram_candidates": 0,
            "invalid": 0,
            "failed": 0,
        }

    if use_gpu:
        add_cuda_dll_dirs()
        from rapidocr_onnxruntime import RapidOCR
        engine = RapidOCR(det_use_cuda=True, cls_use_cuda=True, rec_use_cuda=True)
        for idx, created_sec, path in survivors:
            try:
                arr, edge_density = _load_and_prep_image(str(path))
                res, _ = engine(arr)
                raw_text = "\n".join(str(r[1]).strip() for r in (res or []) if len(r) > 1 and str(r[1]).strip())
                cleaned = clean_ppt_text(raw_text)
                diag = _is_diagram_candidate(cleaned, edge_density)
                if (not cleaned and not diag) or (cleaned and is_invalid_page(cleaned)):
                    invalid += 1
                    results.append(SlideOCRResult(idx, created_sec, "", "invalid", str(path), False))
                else:
                    done += 1
                    results.append(SlideOCRResult(idx, created_sec, cleaned, "done", str(path), diag))
            except Exception:
                failed += 1
                results.append(SlideOCRResult(idx, created_sec, "", "failed", str(path), False))
    else:
        payloads = [(idx, sec, str(path)) for idx, sec, path in survivors]
        path_map = {idx: str(path) for idx, _, path in survivors}
        n_workers = max(1, min(workers, len(payloads)))
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_cpu_worker,
            initargs=(intra_threads,),
        ) as pool:
            for idx, created_sec, text, status, diag in pool.map(_cpu_ocr_task, payloads):
                if status == "done":
                    done += 1
                elif status == "invalid":
                    invalid += 1
                else:
                    failed += 1
                results.append(SlideOCRResult(idx, created_sec, text, status, path_map[idx], diag))

    results.sort(key=lambda r: (r.created_sec, r.index))

    # Stage 4: Collapse progressive animation reveals (e.g., bullet 1 -> bullet 1+2 -> bullet 1+2+3)
    subset_dropped = 0
    merged_into: dict[int, int] = {}
    if collapse_animations:
        done_rows = [r for r in results if r.status == "done" and r.text.strip()]
        if len(done_rows) >= 2:
            kept_dicts, merged = collapse_text_subset(
                [{"idx": r.index, "text": r.text, "created_sec": r.created_sec} for r in done_rows]
            )
            merged_into = {done_rows[a].index: done_rows[b].index for a, b in merged.items()}
            kept_ids = {d["idx"]: d["created_sec"] for d in kept_dicts}
            for r in results:
                if r.status == "done" and r.text.strip() and r.index not in kept_ids:
                    r.status = "subset_dropped"
                    subset_dropped += 1
                    done -= 1
                elif r.index in kept_ids:
                    r.created_sec = kept_ids[r.index]
            results.sort(key=lambda r: (r.created_sec, r.index))

    _record_revisits(results, shown, merged_into)

    diagram_count = sum(1 for r in results if r.status == "done" and r.diagram_candidate)
    stats = {
        "total": len(items),
        "unique": len(survivors),
        "dedup_dropped": dedup_dropped,
        "subset_dropped": subset_dropped,
        "done": done,
        "diagram_candidates": diagram_count,
        "invalid": invalid,
        "failed": failed,
    }
    return results, stats


def extract_pdf_text_fast(
    pdf_path: Path | str,
    *,
    ocr_scanned_fallback: bool = True,
    use_gpu: bool = False,
) -> list[dict]:
    """Extract PDF text via PyMuPDF (<0.1s for native PDFs); selectively OCR scanned pages."""
    import pymupdf

    pdf_path = Path(pdf_path)
    doc = pymupdf.open(str(pdf_path))
    pages: list[dict] = []
    ocr_engine = None

    for i, page in enumerate(doc, 1):
        txt = (page.get_text("text") or "").strip()
        method = "native"
        if len(txt) < 15 and ocr_scanned_fallback:
            pix = page.get_pixmap(dpi=150)
            img_bytes = pix.tobytes("png")
            if ocr_engine is None:
                if use_gpu:
                    add_cuda_dll_dirs()
                from rapidocr_onnxruntime import RapidOCR
                ocr_engine = RapidOCR(det_use_cuda=use_gpu, cls_use_cuda=use_gpu, rec_use_cuda=use_gpu)
            res, _ = ocr_engine(img_bytes)
            ocr_txt = "\n".join(str(r[1]).strip() for r in (res or []) if len(r) > 1 and str(r[1]).strip())
            if len(ocr_txt) > len(txt):
                txt = ocr_txt
                method = "ocr_fallback"
        pages.append({"page": i, "method": method, "text": txt})
    doc.close()
    return pages


def courseware_output_names(files: list[Path]) -> dict[Path, str]:
    """Pick a distinct ``.md`` name per PDF/PPTX; same-named files must not overwrite each other."""
    files = [f for f in files if f.suffix.lower() in (".pdf", ".pptx")]
    stems = Counter(f.stem.lower() for f in files)
    names: dict[Path, str] = {}
    used: set[str] = set()
    for f in files:
        base = f.stem if stems[f.stem.lower()] == 1 else f.name
        name, n = f"{base}.md", 2
        while name.lower() in used:
            name, n = f"{base}_{n}.md", n + 1
        used.add(name.lower())
        names[f] = name
    return names


def extract_pptx_text_fast(pptx_path: Path | str) -> list[dict]:
    """Extract native text & speaker notes from PPTX files in milliseconds."""
    from pptx import Presentation

    prs = Presentation(str(pptx_path))
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                t = shape.text_frame.text.strip()
                if t:
                    parts.append(t)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"[Speaker Notes] {notes}")
        slides.append({"page": i, "method": "native_pptx", "text": "\n".join(parts)})
    return slides


def extract_glossary_terms(texts: list[str], *, max_terms: int = 30) -> list[str]:
    """Extract high-signal technical terms (English/Greek/abbreviations) from PPT OCR to prime ASR."""
    joined = "\n".join(texts)
    en_candidates = re.findall(r"\b[A-Za-z][A-Za-z0-9\-/αβγδ]{1,22}\b", joined)
    stop_en = {
        "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "have", "has",
        "not", "but", "can", "will", "all", "one", "two", "ppt", "pdf", "slide", "page", "figure",
        "fig", "table", "chapter", "section", "fudan", "university", "http", "https", "www", "com",
    }
    counts: Counter[str] = Counter()
    for tok in en_candidates:
        low = tok.lower()
        if low in stop_en or len(tok) < 2 or tok.isdigit():
            continue
        counts[tok] += 1
    return [term for term, _ in counts.most_common(max_terms)]
