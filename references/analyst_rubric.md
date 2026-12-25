# Stage 2 (Distillation): Cross-Lecture Deep Analysis Rubric (Subagent SOP)

Use this rubric during **Stage 2 — Distillation（蒸馏）** when fanning out parallel `research` subagents over the Stage 1 (**Extraction / 提取**) outputs: timeline-aligned `aligned/*.md` files (primary input), anchored `[R###]` transcripts, PPT OCR dumps, `manifest.json` anomalies/diagram flags, extracted official slides, homework, and past exams.

## Golden Rule: Zero Per-Lecture Summaries!
Do **NOT** summarize lectures chronologically for human reading. Every extracted fact must serve one of two goals:
1. **Understanding the instructor's exact exam boundaries, grading rubrics, and traps**
2. **Maximizing load reduction (减负) while retaining 100% lossless accuracy on testable content**

## Required 6-Part Extraction Schema (Per Subagent Slice)
Every subagent assigned a slice of lectures (e.g., 1 professor or 2–6 lectures) must read **every line** of its assigned `aligned/*.md` (and cross-check `ppt_ocr/*.txt` or visually inspect key `visual_review_slides` JPGs via `read_file` for summary tables, quiz images, or dense diagrams) and return:

### 1. Exam Logistics, Grading Rules & Instructor Style (Exact Quotes + `[MM-DD R###]`)
- Score weights (homework/quiz/lab/midterm/final), grading strictness, curve/no-curve statements.
- Question formats (MCQ count/options, T/F, Fill-in, Short Answer, Essay, Calculations, Drawing requirements, English terminology ratio & whether spelling memorization is required).
- Instructor's testing philosophy (rote precision vs cross-chapter reasoning vs textbook-only vs past-exam reuse).

### 2. Accurate Lecture Index & Gap/Anomaly Detection
- Actual date, actual lecturer (verify against audio/Slide 1, do NOT trust metadata blindly!), exact chapters/sections covered, and slide page spans.
- Flag any **misrecorded classroom audio**, **missing playback/holidays**, **missing slides**, or **textbook-vs-slide chapter reordering**.

### 3. Negative Scope / Load Reduction Ledger (❌ 明确不考 / 略讲 / 砍掉不背)
- List every chapter, section, derivation, formula, chemical structure, pathway step, or frontier story the instructor explicitly excluded, downgraded to "了解", or delegated to another course.
- Every exclusion **MUST cite the exact `[MM-DD R###]` quote** so the student can drop it with 100% confidence.

### 4. High-Yield Core Exam Points & Cross-Topic Synthesis (🔥 必考核心)
- Exact definitions, equations, pathways, tables, clinical cases/drug targets, chip/symbol conventions, or mechanisms emphasized, repeated, or hinted as exam questions.
- Explicit **grading rubrics / deduction red lines** (e.g., "must draw logic diagram, never write 图略", "must include 'from amino acid catabolism' in definition", "single value vs interval").
- **English terminology bank**: every English term explicitly highlighted for recognition or translation.

### 5. Complete In-Class Quizzes, Worked Examples, Homework & Summary Slides
- Extract every quiz question, worked example, blackboard correction, homework problem number, and end-of-chapter "重点/Summary" slide verbatim with verified answers.

### 6. Classroom Errata, Textbook Updates & Verbal Slips (勘误总表)
- Capture every instructor correction to slides, textbooks, online quiz systems, or prior lectures.
- Flag brief verbal slips vs. the authoritative slide/textbook truth so neither the student nor AI memorizes an error.

## Cross-Lecture Synthesis Checklist (Main Agent)
After all subagents return:
1. **Reconcile contradictions across time**: Later lectures override earlier lectures (especially final-lecture exam reviews and guest exam-author briefings).
2. **Cross-audit Transcripts vs. Courseware**: Note every slide/chapter skipped in class (almost always excluded) and every class-added topic missing from the textbook (often high-yield).
3. **Never add an unsolicited study plan**: Only generate a day-by-day schedule if the user explicitly asks for one.
