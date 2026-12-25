---
name: course-distill
description: >
  AI-first university course ingestion, timeline multimodal alignment, and
  exam-intelligence distillation pipeline (5-tier hardware adaptive: NVIDIA CUDA
  12G/8G/4-6G, Apple Silicon MLX, or CPU-only SenseVoice-ONNX). Replaces manual
  lecture-replay browsing and noisy per-lecture summaries by: (1) ingesting
  online lectures (e.g., Fudan iCourse, with optional MCP courseware hooks and
  optional multi-account isolation) or ANY local video/audio/PDF via fetch-local,
  (2) running an overlapped 3-stage pipeline + timeline multimodal alignment
  (embedding [SLIDE k @ HH:MM:SS] inline into [R###] transcripts + collapsing
  progressive PPT animations + flagging diagram slides), and (3) cross-lecture
  parallel deep reading to produce 4 deliverables: anchored transcript ZIP,
  courseware archive/OCR, lossless AI tutoring context, and human-readable exam
  focus & load-reduction guide (TIP). Use whenever the user wants to ingest,
  update, audit, or distill any university course.
---

# Course Distill

## Core Philosophy
- **Zero per-lecture summaries**: Raw capture (`aligned/*.md` timeline-fused PPT+speech, `[R###]` transcripts, official PDFs) is for AI, not humans.
- **Timeline multimodal alignment**: Always read `aligned/*.md` first (or run `course-distill align` on existing transcripts + PPT OCR) so every spoken reference ("看这一页中间这个表") is bound directly to its exact slide OCR and diagram flags.
- **Cross-lecture intelligence**: Read the **entire course** holistically via parallel `research` subagents so late-semester reviews, guest exam-author briefings, textbook errata, and negative-scope exclusions override earlier noise.
- **No unsolicited study plans**: Never generate a day-by-day study schedule unless explicitly requested.

## 5-Tier Hardware-Adaptive Engine Selection
Run `course-distill probe-hw` or `course-distill doctor` to inspect the active machine:
- **NVIDIA ≥12 GB (`tier1_cuda_high`)**: `qwen3-asr-1.7b` BF16 `B=16`
- **NVIDIA 7.5–11.5 GB (`tier2_cuda_mid`)**: `qwen3-asr-1.7b` BF16 `B=12` (~41x realtime, 6.5 GB peak VRAM) + multi-process 0-VRAM CPU RapidOCR + PyMuPDF (<0.1s/PDF)
- **NVIDIA 4–6 GB (`tier3_cuda_low`)**: `qwen3-asr-0.6b` BF16 `B=8` (~2.8 GB peak VRAM)
- **Apple Silicon (`tier4_apple_silicon`)**: `MLX` / `sensevoice-onnx`
- **CPU-only laptops (`tier5_cpu_only`)**: `sensevoice-onnx` (INT8 via `sherpa-onnx`, 15–30x realtime, zero PyTorch required)
- Use `--engine whisper-turbo` only for pure-English courses.

## Accounts & Optional MCP Routing
- Default single account (`account1`) works out of the box via `course-distill login` (stored encrypted outside Git). Additional named accounts (`--account <name>`) are purely optional.
- If an account has `mcp_enabled: true` in `course-distill accounts`, also pull official courseware, assignments, syllabus, and exam schedules via the configured MCP server (e.g., `fudan-campus`).
- For **any external/local course** (any university, MOOC, or local recording), use `course-distill fetch-local --media <DIR> --slides <DIR> --title <NAME> --out <OUT>`.

## Step-by-Step Workflow

### Step 1: Check Environment & Discover Course
```bash
course-distill doctor
course-distill list-courses
```

### Step 2: Run Overlapped Local Ingestion + Timeline Alignment
```bash
# Online course mode
course-distill fetch-course --course-id <COURSE_ID> --out "<WORK_DIR>" --courseware-dir "<OPTIONAL_LOCAL_SLIDES>"

# Or universal local video/audio + PDF/PPTX mode
course-distill fetch-local --media "<MEDIA_DIR>" --slides "<SLIDES_DIR>" --title "<COURSE_NAME>" --out "<WORK_DIR>"
```
- Emits: `aligned/*_aligned.md` (primary AI input with inline `[SLIDE k @ HH:MM:SS]`), `transcripts/*.txt` (anchored `[R###]`), `ppt_ocr/*.txt`, `courseware_text/*.md`, `manifest.json` (with `visual_review_slides`), and `<Course>_全N讲完整转译稿.zip`.
- Supports incremental runs (`--lectures "35,36"` or automatic caching of finished lectures).

### Step 3: Pull Supplemental Courseware (Optional MCP Hook)
When `manifest.json` shows `mcp_bridge.mcp_enabled == true`:
1. Fetch official courseware list, assignments, syllabus, and exam schedule via the configured MCP server.
2. Run `course-distill extract-slides --input <DIR> --out <OUT>` for downloaded PDFs/PPTXs.
3. Visually inspect `visual_review_slides` or diagram-heavy exam pages via `read_file` image mode when needed.

### Step 4: Cross-Lecture Parallel Deep Reading
Read `references/analyst_rubric.md`, then fan out parallel `research` subagents over `aligned/*.md` + extracted courseware (3–6 lectures or 1 lecturer per subagent). Verify actual lecturer from audio/Slide 1 and flag anomalies/errata.

### Step 5: Distill the 4 Standard Deliverables
Read `references/output_schemas.md` and write all 4 outputs to the target course folder:
1. `<课程名>期末考试范围_AI上下文.md`
2. `<课程名>期末考试TIP.md`
3. `<课程名>_全N讲完整转译稿.zip`
4. `课件与资料/`
