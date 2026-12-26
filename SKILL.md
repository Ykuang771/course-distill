---
name: course-distill
description: >
  Two-stage AI-first university course Extraction + Distillation pipeline
  (5-tier hardware adaptive: NVIDIA CUDA 12G/8G/4-6G, Apple Silicon MLX, or
  CPU-only SenseVoice-ONNX). Cleanly separates:
  Stage 1 — Extraction (提取): local CLI/compute converts online lectures
  (e.g., Fudan iCourse with optional MCP hooks) or ANY local audio/video/PDF
  into lossless OCR, anchored [R###] ASR transcripts, timeline-aligned
  multimodal markdown (aligned/*.md), and anomaly-checked manifest.json;
  Stage 2 — Distillation (蒸馏): AI agents put extracted corpus to work via
  cross-lecture parallel deep reading and visual slide checks to produce 4
  deliverables (AI sovereign context, human exam TIP, renamed transcript ZIP,
  and courseware/OCR audit). Supports full Extraction+Distillation, extract-only,
  or distill-only on existing extracted corpora.
---

# Course Distill — 两阶段流程：「提取（Extraction） + 蒸馏（Distillation）」

## Core Architecture: Clean Two-Stage Decoupling
- **Stage 1 · Extraction（提取 · 本地脚本与算力）**: Turns raw video/audio, classroom PPT captures, and PDF/PPTX slides into lossless, timestamp-anchored, timeline-aligned machine-readable corpus (`aligned/*.md`, `transcripts/*.txt`, `ppt_ocr/*.txt`, `courseware_text/*.md`, `manifest.json`). Zero cloud LLM tokens spent.
- **Stage 2 · Distillation（蒸馏 · AI 把提取信息拿来用）**: Parallel `research` subagents read the entire course holistically (zero per-lecture summaries!), visually verify flagged diagram slides, reconcile cross-lecture contradictions/errata, and distill the 4 standard deliverables.
- **Composable modes**: Run **Extraction + Distillation** end-to-end, **Extraction only** (batch/incremental capture), or **Distillation only** (directly consume an existing extracted folder or re-distill after adding new slides/past exams).
- **No unsolicited study plans**: Never generate a day-by-day study schedule unless explicitly requested.

## 5-Tier Hardware-Adaptive Engine Selection (Stage 1)
Run `course-distill probe-hw` or `course-distill doctor` to inspect the active machine:
- **NVIDIA ≥12 GB (`tier1_cuda_high`)**: `qwen3-asr-1.7b` BF16 `B=16`
- **NVIDIA 7.5–11.5 GB (`tier2_cuda_mid`)**: `qwen3-asr-1.7b` BF16 `B=12` (~41x realtime, 6.5 GB peak VRAM) + multi-process 0-VRAM CPU RapidOCR + PyMuPDF (<0.1s/PDF)
- **NVIDIA 4–6 GB (`tier3_cuda_low`)**: `qwen3-asr-0.6b` BF16 `B=8` (~2.8 GB peak VRAM)
- **Apple Silicon (`tier4_apple_silicon`)**: `sensevoice-onnx` (no PyTorch required)
- **CPU-only laptops (`tier5_cpu_only`)**: `sensevoice-onnx` (INT8 via `sherpa-onnx`, 15–30x realtime, zero PyTorch required)
- Use `--engine whisper-turbo --language en` only for pure-English courses (install once: `uv pip install -e ".[whisper]"`).

## Accounts & Optional MCP Routing
- Default single account (`account1`) works out of the box via `course-distill login` (encrypted outside Git). Additional named accounts (`--account <name>`) are purely optional.
- If an account has `mcp_enabled: true` in `course-distill accounts`, Stage 2 also pulls official courseware, assignments, syllabus, and exam schedules via the configured MCP server (e.g., `fudan-campus`).
- For **any external/local course** (any university, MOOC, or local recording), use `course-distill fetch-local --media <DIR> --slides <DIR> --title <NAME> --out <OUT>`.

---

## Stage 1: Extraction（提取 — OCR、语音转译与时间轴对齐）

### Step 1.1: Check Environment & Discover Course
```bash
course-distill doctor
# First-time setup (installs hardware-matched deps + pre-fetches ASR model from ModelScope/HF):
# course-distill setup --apply
course-distill list-courses
```

### Step 1.2: Extract Raw Corpus (OCR + ASR + Timeline Alignment)
```bash
# Online course extraction (1-ahead overlapped prefetch + 3x audio retry/MP4 fallback)
course-distill fetch-course --course-id <COURSE_ID> --out "<WORK_DIR>" --courseware-dir "<OPTIONAL_LOCAL_SLIDES>"

# Or universal local video/audio + PDF/PPTX extraction
course-distill fetch-local --media "<MEDIA_DIR>" --slides "<SLIDES_DIR>" --title "<COURSE_NAME>" --out "<WORK_DIR>"

# Standalone helpers (optional): extract PDF/PPTX only, or fuse existing transcripts + PPT OCR
course-distill extract-slides --input "<SLIDES_DIR>" --out "<WORK_DIR>/courseware_text"
course-distill align --transcripts "<WORK_DIR>/transcripts" --ppt-ocr "<WORK_DIR>/ppt_ocr" --out "<WORK_DIR>/aligned"
```
- **Extraction outputs**: `aligned/*_aligned.md` (inline `[SLIDE k @ HH:MM:SS]` + `[R###]`), `transcripts/*.txt`, `ppt_ocr/*.txt`, `courseware_text/*.md`, `manifest.json` (with `extraction_anomalies` and `visual_review_slides`), and raw `<Course>_全N讲完整转译稿.zip`.
- **Incremental & cache-aware**: Finished lectures are skipped automatically; pass `--lectures "35,36"` for targeted updates.
- If the user asked for **extract-only**, stop here and report the extracted corpus stats + any `extraction_anomalies`.

---

## Stage 2: Distillation（蒸馏 — 把提取出的信息拿来用）

### Step 2.1: Pull Supplemental Courseware & Audit Gaps (Optional MCP Hook)
When `manifest.json` shows `mcp_bridge.mcp_enabled == true`:
1. Fetch official courseware list, assignments, syllabus, and exam schedule via the configured MCP server.
2. Run `course-distill extract-slides --input <DIR> --out <OUT>` for downloaded PDFs/PPTXs.
3. Review `manifest.json`'s `extraction_anomalies` (e.g. `no_or_low_ppt_capture`, `short_audio_under_10min`) before reading.

### Step 2.2: Cross-Lecture Parallel Deep Reading
Read `references/analyst_rubric.md`, then fan out parallel `research` subagents over `aligned/*.md` + extracted courseware (2–6 lectures or 1 lecturer per subagent).
- Verify actual lecturer from audio + Slide 1 (never trust metadata blindly).
- Visually inspect key `visual_review_slides` (summary tables, quiz images, dense diagrams/formulas) via `read_file` image mode when OCR collapses or omits visual labels.
- Flag misrecorded lectures, `NO SIGNAL` screen captures, truncated endings, hidden lab-session modules, and all instructor verbal slips / PPT typos.

### Step 2.3: Synthesize the 4 Standard Deliverables
Read `references/output_schemas.md`, reconcile all cross-lecture contradictions (later reviews override earlier lectures), and write all 4 deliverables to the target course folder:
1. `<课程名>期末考试范围_AI上下文.md` (AI sovereign tutoring & grading context)
2. `<课程名>期末考试TIP.md` (Human-first exam brief & 30%–40% load reduction)
3. `<课程名>_全N讲完整转译稿.zip` (Descriptively renamed `[R###]` transcripts + `README.txt`)
4. `课件与资料/` (`ppt_ocr/`, `aligned/`, extracted official courseware, `manifest.json` & gap checklist)
