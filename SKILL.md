---
name: course-distill
description: >
  Two-stage AI-first university course Extraction + Distillation pipeline
  (5-tier hardware adaptive: NVIDIA CUDA 12G/8G/4-6G, Apple Silicon ONNX, or
  CPU-only SenseVoice-ONNX). Cleanly separates:
  Stage 1 — Supervise extraction (提取、监控、排错、补跑与验收). The local CLI converts online lectures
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
- **Stage 1 · Extraction（提取 · 本地脚本与算力）**: Supervise the local CLI through verification. ASR and OCR run locally. The supervising Agent may consume model tokens.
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
When asked to run extraction, execute and monitor it through completion by default. If the user only wants instructions or distillation, skip execution. Identify the requested scope, source and output folder. Check for an existing process writing there before starting. Skip login and course discovery for local files.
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

### Step 1.3: Monitor, recover and verify（默认跟跑到验收）

1. Keep the terminal session or process handle and capture its exit code. Wait between checks (typically 30–60 seconds) and inspect the latest output and `course-distill status --out "<WORK_DIR>"`. Report meaningful progress and blockers. Never start a second writer in that folder. Keep credentials, cookies, signed URLs and private course content out of progress reports.
2. Compare the manifest modification time with the launch time. A checkpoint can be missing or stale during startup. `run.pending` includes in-flight work. A long OCR or ASR step can leave the snapshot unchanged. Check the process, log and output activity before diagnosing a stall. If the session was interrupted, reconnect to the running process when possible.
3. After exit, inspect `run.failed`, `run.pending`, `stopped_early`, `failed_lectures` and the last error. Check the source, disk space, ffmpeg, model availability, network and login as relevant. Correct recoverable problems within the authorized scope. If interactive authentication is required, report the blocked step. Avoid repeated identical retries when the cause persists.
4. Retry with the original arguments and output folder. For targeted online recovery include both failed and unprocessed requested lectures in `--lectures`. Check `sub_id` if the replay list changed. For local files rerun the same media selection. Preserve caches and `*.timing.json`. Use `align` for alignment-only repairs. Switching language or engine leaves existing transcripts cached, so use a separate directory for a deliberate fresh transcription.
5. Verify exit code, `run.finalized` and coverage against the original selection. A successful `status` only confirms a readable snapshot. Inspect `manifest.json` for failures outside a subset, no-playback entries and extraction anomalies. Check each expected transcript for nonempty `[R###]` text, open the ZIP and compare its entries with the expected transcripts, and verify supplied courseware outputs. For online courses inspect PPT OCR, aligned files, diagram paths and suspiciously short recordings. Local media alone produces transcripts without synchronized classroom slides.
6. Report completed, failed, pending and unavailable lectures separately with output paths. State any gaps before distillation. For **extract-only**, finish here.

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
