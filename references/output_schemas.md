# Stage 2 (Distillation): Output Deliverable Schemas (4 Standard Artifacts)

Stage 1 (**Extraction / 提取**) produces the lossless machine-readable raw corpus (`aligned/*.md`, `transcripts/*.txt`, `ppt_ocr/*.txt`, `courseware_text/*.md`, `manifest.json`).
Stage 2 (**Distillation / 蒸馏**) turns that extracted corpus into **4 standardized deliverables** in the target course folder (no unsolicited study plan unless explicitly requested):

---

## Deliverable 1: `<课程名>期末考试范围_AI上下文.md` (AI-First Sovereign Context)
Purpose: Attach to any AI assistant (Antigravity / ChatGPT / Claude / NotebookLM) alongside textbook/slides so the AI behaves like a top TA who attended every minute of this exact professor's class.

Required sections:
1. **System Instructions & Usage Contract (6 strict rules)**:
   - Rule 1: Always check exact exam tier (`🔥🔥 核心必考` / `🔥 掌握` / `了解` / `❌ 不考`) before answering.
   - Rule 2: Never quiz or push excluded (`❌`) content.
   - Rule 3: Prioritize instructor/slide conventions and symbols over generic textbook/web conventions.
   - Rule 4: When grading user solutions, systematically check every deduction red line.
   - Rule 5: Proactively flag classroom errata / textbook updates / missing-recording gaps.
   - Rule 6: Match mock questions strictly to the real exam's question-type DNA and difficulty; do not force a study schedule unless asked.
2. **Global Exam Logistics & Full Lecture `[MM-DD R###]` Index Table**.
3. **Module-by-Module Exam Tier & Negative Scope Matrix** (instant lookup table for AI).
4. **High-Density Reference Cards** (core formulas/pathways/tables, English term bank, cross-chapter comparisons, clinical/application targets, deduction red lines).
5. **Lossless Per-Module Instructor Rulings & Verbatim In-Class Quiz/Homework/Past-Exam Bank**.
6. **Mock-Exam Generation Spec & Full Classroom Errata Table**.

---

## Deliverable 2: `<课程名>期末考试TIP.md` (Human-First High-Signal Brief)
Purpose: Zero-fluff decision and high-yield review guide for a human student. Uses callouts, compact comparison tables, and exact `[MM-DD R###]` citations.

Required sections:
1. **Executive Overview & Instructor Exam Profile** (weights, question types, English ratio, biggest score-loss zones, data-integrity alerts).
2. **Negative Scope / Load Reduction List (先划掉不考的 30%–40%)**.
3. **Pre-Exam Cheat Cards** (master tables, English term recognition bank, unifying rules, clinical/application quick cards).
4. **Module-by-Module High-Yield Breakdown** (organized logically across lectures, NOT raw chronological summaries; includes deduction traps and classroom original problems).
5. **Errata & Courseware Gap Checklist**.

---

## Deliverable 3: `<课程名>_全N讲完整转译稿.zip` (Traceable Raw Corpus)
- All lectures renamed cleanly: `01_YYYY-MM-DD_教师_核心主题.txt` (UTF-8, `[R###] (HH:MM:SS-HH:MM:SS)` anchors matching every citation in Deliverables 1 & 2).
- `README.txt` documenting lecture count, holiday/reschedule notes, misrecording warnings, and lecturer mapping.

---

## Deliverable 4: `课件与资料/` (Courseware Archive, Timeline Alignment & Audit)
- **With MCP enabled (e.g., Account 1)**: Downloaded official eLearning slides/PDFs/assignments/syllabus + native extracted text + cleanly renamed `ppt_ocr/` & `aligned/` timeline-fused markdown + `manifest.json` + slide-vs-lecture coverage & gap checklist.
- **Standalone / Local mode (e.g., Account 2)**: Cleanly renamed per-lecture `ppt_ocr/` markdown dumps + `aligned/` timeline-fused markdown + `manifest.json` + gap checklist (`课件缺漏与核查清单.md`) flagging any `NO SIGNAL` captures, unshown slide pages, or lab-session modules to verify when official slides are supplied manually.
