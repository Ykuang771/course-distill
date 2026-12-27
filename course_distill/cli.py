"""Command-line interface for Course_Distill."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from course_distill.accounts import list_accounts, load_account, migrate_from_legacy
from course_distill.engines.ocr_fast import courseware_output_names, extract_pdf_text_fast, extract_pptx_text_fast
from course_distill.hardware import detect_hardware
from course_distill.pipeline import (
    align_course_dir,
    create_icourse_client,
    extraction_status,
    ingest_icourse_course,
    ingest_local_course,
)
from course_distill.setup_wizard import (
    download_recommended_models,
    run_adaptive_setup,
    run_doctor,
    run_interactive_login,
)


def _parse_indices(spec: str | None) -> list[int] | None:
    if spec is None:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            raise ValueError("Empty lecture number in --lectures")
        if "-" in part:
            a, b = map(int, part.split("-", 1))
            if a < 1 or b < a:
                raise ValueError(f"Invalid lecture range: {part}")
            out.extend(range(a, b + 1))
        else:
            idx = int(part)
            if idx < 1:
                raise ValueError(f"Invalid lecture number: {part}")
            out.append(idx)
    return sorted(set(out))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="course-distill",
        description="Two-stage university course Extraction (OCR + ASR + Alignment) & AI Distillation toolkit",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("probe-hw", help="[Setup] Detect 5-tier OS/CPU/GPU/VRAM profile and optimal ASR/OCR parameters")
    sub.add_parser("doctor", help="[Setup] Check ffmpeg, CUDA/ONNX runtimes, ModelScope/HF mirror speed, and accounts")

    p_setup = sub.add_parser("setup", help="[Setup] Generate (or apply with --apply) hardware-adaptive install + model pre-fetch")
    p_setup.add_argument("--apply", action="store_true", help="Actually execute install commands and pre-fetch matched ASR model")
    p_setup.add_argument("--skip-models", action="store_true", help="Install dependencies only without pre-fetching ASR weights")

    p_dlm = sub.add_parser("download-models", help="[Setup] Pre-fetch & verify hardware-matched ASR model (ModelScope first, HF fallback)")
    p_dlm.add_argument("--engine", default=None, help="Optional override: qwen3-asr-1.7b | qwen3-asr-0.6b | sensevoice-onnx | whisper-turbo")
    p_dlm.add_argument("--check", action="store_true", help="Check local cache status without downloading")

    p_login = sub.add_parser("login", help="[Setup] Interactive encrypted credential setup for an account")
    p_login.add_argument("--account", default="account1")

    sub.add_parser("accounts", help="[Setup] List configured accounts and optional MCP hook status")
    sub.add_parser("migrate-secrets", help="[Setup] Migrate DPAPI credentials from legacy iCourseNotes store")

    p_list = sub.add_parser("list-courses", help="[Extract] List enrolled online courses (Fudan iCourse) for an account")
    p_list.add_argument("--account", default="account1")
    p_list.add_argument("--term-offset", type=int, default=0, help="0=current term, 1=previous term, ...")

    p_status = sub.add_parser("status", help="[Extract] Read the latest extraction checkpoint as JSON")
    p_status.add_argument("--out", required=True, help="Output directory used by fetch-course or fetch-local")

    p_fetch = sub.add_parser("fetch-course", help="[Extract] Online course download + PPT OCR + ASR + timeline alignment")
    p_fetch.add_argument("--account", default="account1")
    p_fetch.add_argument("--course-id", required=True)
    p_fetch.add_argument("--out", required=True, help="Output directory for aligned/, transcripts/, ppt_ocr/, ZIP & manifest")
    p_fetch.add_argument("--engine", default=None, help="qwen3-asr-1.7b | qwen3-asr-0.6b | sensevoice-onnx | whisper-turbo | whisper-large-v3")
    p_fetch.add_argument("--language", default=None, choices=("auto", "zh", "en"), help="Speech language for qwen/whisper engines (default: qwen=zh, whisper=auto)")
    p_fetch.add_argument("--lectures", default=None, help="Optional subset, e.g. '1-5,35,36'")
    p_fetch.add_argument("--courseware-dir", default=None, help="Optional folder of local PDF/PPTX slides")
    p_fetch.add_argument("--keep-audio", action="store_true")

    p_local = sub.add_parser("fetch-local", help="[Extract] Universal local audio/video + PDF/PPTX extraction (any university/MOOC)")
    p_local.add_argument("--media", required=True, help="Local audio/video file or folder (.mp4/.m4a/.mp3/.wav/...)")
    p_local.add_argument("--out", required=True, help="Output directory")
    p_local.add_argument("--title", default="LocalCourse", help="Course title for outputs and ZIP")
    p_local.add_argument("--slides", default=None, help="Optional local folder of PDF/PPTX courseware")
    p_local.add_argument("--engine", default=None, help="qwen3-asr-1.7b | qwen3-asr-0.6b | sensevoice-onnx | whisper-turbo")

    p_local.add_argument("--language", default=None, choices=("auto", "zh", "en"), help="Speech language for qwen/whisper engines (default: qwen=zh, whisper=auto)")

    p_align = sub.add_parser("align", help="[Extract] Post-hoc fuse existing transcripts/ + ppt_ocr/ into timeline-aligned markdown")
    p_align.add_argument("--transcripts", required=True, help="Directory of anchored [R###] transcript .txt files")
    p_align.add_argument("--ppt-ocr", required=True, help="Directory of *_ppt.txt OCR files")
    p_align.add_argument("--out", required=True, help="Output directory for *_aligned.md files")

    p_ocr = sub.add_parser("extract-slides", help="[Extract] Fast-extract text from local PDF/PPTX courseware folder (<0.1s/file)")
    p_ocr.add_argument("--input", required=True, help="File or directory of PDF/PPTX slides")
    p_ocr.add_argument("--out", required=True, help="Output directory for extracted markdown")
    p_ocr.add_argument("--gpu", action="store_true", help="Use GPU RapidOCR for scanned PDF fallback pages")

    args = parser.parse_args(argv)

    if args.cmd == "probe-hw":
        print(json.dumps(detect_hardware().to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "doctor":
        print(json.dumps(run_doctor(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "setup":
        print(json.dumps(run_adaptive_setup(apply=args.apply, skip_models=args.skip_models), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "download-models":
        print(json.dumps(download_recommended_models(args.engine, check_only=args.check), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "login":
        print(json.dumps(run_interactive_login(args.account), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "accounts":
        print(json.dumps(list_accounts(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "migrate-secrets":
        print(json.dumps(migrate_from_legacy(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "list-courses":
        acc = load_account(args.account)
        vpn, _client = create_icourse_client(acc)
        from course_distill.icourse.personal_courses import my_courses
        courses = my_courses(vpn, offset=args.term_offset)
        print(json.dumps({"account": acc.name, "mcp_enabled": acc.mcp_enabled, "courses": courses}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "status":
        snapshot = extraction_status(Path(args.out))
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
        return 0 if snapshot["checkpoint"] == "available" else 1

    if args.cmd == "fetch-course":
        try:
            indices = _parse_indices(args.lectures)
        except ValueError:
            p_fetch.error("Use positive lecture numbers and ascending ranges, e.g. --lectures 1-5,35,36")
        acc = load_account(args.account)
        manifest = ingest_icourse_course(
            account=acc,
            course_id=str(args.course_id),
            out_dir=Path(args.out),
            engine_name=args.engine,
            lecture_indices=indices,
            keep_raw_audio=args.keep_audio,
            courseware_dir=Path(args.courseware_dir) if args.courseware_dir else None,
            language=args.language,
        )
        return 1 if manifest["failed_lectures"] else 0

    if args.cmd == "fetch-local":
        manifest = ingest_local_course(
            media_dir=Path(args.media),
            out_dir=Path(args.out),
            course_title=args.title,
            slides_dir=Path(args.slides) if args.slides else None,
            engine_name=args.engine,
            language=args.language,
        )
        return 1 if manifest["failed_lectures"] else 0

    if args.cmd == "align":
        res = align_course_dir(Path(args.transcripts), Path(args.ppt_ocr), Path(args.out))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "extract-slides":
        src = Path(args.input)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        files = [src] if src.is_file() else sorted(src.rglob("*"))
        names = courseware_output_names(files)
        summary = []
        for f in files:
            if f.suffix.lower() == ".pdf":
                pages = extract_pdf_text_fast(f, use_gpu=args.gpu)
                dst = out / names[f]
                dst.write_text("\n\n".join(f"## Page {p['page']} [{p['method']}]\n{p['text']}" for p in pages), encoding="utf-8")
                summary.append({"file": f.name, "pages": len(pages), "out": str(dst)})
            elif f.suffix.lower() == ".pptx":
                slides = extract_pptx_text_fast(f)
                dst = out / names[f]
                dst.write_text("\n\n".join(f"## Slide {s['page']}\n{s['text']}" for s in slides), encoding="utf-8")
                summary.append({"file": f.name, "pages": len(slides), "out": str(dst)})
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
