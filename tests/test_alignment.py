"""Slide <-> speech timeline alignment."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from course_distill import pipeline
from course_distill.engines import ocr_fast
from course_distill.engines.aligner import align_existing_files, build_aligned_markdown, parse_ppt_ocr
from course_distill.engines.ocr_fast import SlideOCRResult
from course_distill.engines.ppt_dedup import collapse_text_subset
from course_distill.engines.qwen_segmentation import deduplicated_chunk_rows
from course_distill.engines.rows import join_speech, row_from_subclips

META = dict(lecture_idx=1, date="2026-03-05", sub_id="9", title="t")


def body(rows, slides):
    md, stats = build_aligned_markdown(**META, teacher="x", rows=rows, slides=slides)
    return [ln for ln in md.splitlines() if ln.startswith(("[R", "> **[SLIDE"))], stats


def slide(no, sec, text="content", **extra):
    return {"slide_no": no, "created_sec": sec, "text": text, **extra}


class Placement(unittest.TestCase):
    def test_readme_example_puts_slide_above_its_block(self):
        blocks, _ = body([{"start": 3106, "end": 3220, "text": "比较表"}], [slide(21, 3124)])
        self.assertTrue(blocks[0].startswith("> **[SLIDE 21 @ 00:52:04]"))
        self.assertTrue(blocks[1].startswith("[R001]"))

    def test_flip_in_last_seconds_belongs_to_next_block(self):
        rows = [{"start": 0, "end": 120, "text": "one"}, {"start": 120, "end": 240, "text": "two"}]
        blocks, _ = body(rows, [slide(1, 115)])
        self.assertEqual([b[:6] for b in blocks], ["[R001]", "> **[S", "[R002]"])

    def test_block_is_split_at_the_flip_and_keeps_its_number(self):
        row = row_from_subclips(
            {"start": 0.0, "end": 90.0, "subclip_starts": [0.0, 30.0, 60.0]}, {0: "甲", 1: "乙", 2: "丙"}
        )
        blocks, _ = body([row], [slide(1, 0), slide(2, 62)])
        self.assertEqual(blocks[1], "[R001] (00:00:00-00:01:00) 甲乙")
        self.assertTrue(blocks[2].startswith("> **[SLIDE 02"))
        self.assertEqual(blocks[3], "[R001] (00:01:00-00:01:30) 丙")

    def test_overlap_trimmed_rows_keep_their_text(self):
        first = {"start": 0, "end": 62, "text": "abcdefgh", "segments": [{"start": 0, "end": 62, "text": "abcdefgh"}]}
        second = {
            "start": 60, "end": 120, "text": "cdefghX Y",
            "segments": [{"start": 60, "end": 90, "text": "cdefghX"}, {"start": 90, "end": 120, "text": "Y"}],
        }
        rows = deduplicated_chunk_rows([first, second])
        blocks, _ = body(rows, [slide(1, 91)])
        self.assertEqual(blocks[1:], ["[R002] (00:01:00-00:01:30) X", blocks[2], "[R002] (00:01:30-00:02:00) Y"])

    def test_unusable_segments_fall_back_to_whole_row(self):
        row = {"start": 0, "end": 60, "text": "real", "segments": [{"start": 0, "end": 60, "text": "other"}]}
        self.assertEqual(body([row], [])[0], ["[R001] (00:00:00-00:01:00) real"])


class PptOcrFile(unittest.TestCase):
    def test_missing_header_and_multiline_speech_do_not_lose_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            ppt, tr, out = (Path(tmp) / n for n in ("l_ppt.txt", "l.txt", "l.md"))
            tr.write_text("[R005] (00:00:00-00:01:00) first line\nsecond line\n", encoding="utf-8")
            align_existing_files(tr, ppt, out)
            original = out.read_text(encoding="utf-8")
            self.assertIn("[R005]", original)
            self.assertIn("second line", original)
            tr.write_text("# incomplete", encoding="utf-8")
            with self.assertRaises(ValueError):
                align_existing_files(tr, ppt, out)
            self.assertEqual(original, out.read_text(encoding="utf-8"))

    def test_realign_keeps_clip_boundaries_and_skipped_anchor_numbers(self):
        row = row_from_subclips(
            {"start": 0, "end": 60, "subclip_starts": [0, 30]}, {0: "hello", 1: "there"}
        )
        rows = [{"text": ""}, row]
        with tempfile.TemporaryDirectory() as tmp:
            ppt, tr, out = (Path(tmp) / n for n in ("l_ppt.txt", "l.txt", "l.md"))
            slides = pipeline._write_ppt_ocr_md(ppt, **META, slides=[
                SlideOCRResult(1, 0, "Apoptosis: single cell", "done", diagram_candidate=True),
                SlideOCRResult(2, 30, "Apoptosis: single cell. membrane intact", "done"),
            ])
            pipeline._write_anchored_transcript(tr, **META, teacher="x", rows=rows)
            original, _ = build_aligned_markdown(**META, teacher="x", rows=rows, slides=slides)
            stats = align_existing_files(tr, ppt, out)
            self.assertEqual(stats["slides_embedded"], 2)
            self.assertEqual(original.count("[R002]"), 2)
            self.assertEqual(out.read_text(encoding="utf-8"), original)

            tr.write_text(tr.read_text(encoding="utf-8").replace("hello there", "edited"), encoding="utf-8")
            align_existing_files(tr, ppt, out)
            self.assertIn("[R002] (00:00:00-00:01:00) edited", out.read_text(encoding="utf-8"))
            tr.with_suffix(".timing.json").write_text("{", encoding="utf-8")
            self.assertEqual(align_existing_files(tr, ppt, out)["rows"], 1)

    def test_diagram_and_revisit_survive_the_round_trip(self):
        slides = [
            SlideOCRResult(1, 5, "Cell cycle overview", "done", "a.jpg", False, [300]),
            SlideOCRResult(2, 200, "Krebs cycle map", "done", "b.jpg", True),
            SlideOCRResult(3, 400, "Apoptosis table", "done", "c.jpg", False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ppt, tr, out = (Path(tmp) / n for n in ("l_ppt.txt", "l.txt", "l.md"))
            written = pipeline._write_ppt_ocr_md(ppt, **META, slides=slides)
            pipeline._write_anchored_transcript(
                tr, **META, teacher="x", rows=[{"start": 0, "end": 480, "text": "speech"}]
            )
            parsed = parse_ppt_ocr(ppt)
            stats = align_existing_files(tr, ppt, out)
        self.assertEqual(parsed, [{k: v for k, v in s.items() if k != "source_path"} for s in written])
        self.assertEqual((stats["slides_embedded"], stats["diagram_candidates"], stats["slide_revisits"]), (3, 1, 1))


class Dedup(unittest.TestCase):
    def test_animation_build_keeps_first_shown_time(self):
        steps = ["Apoptosis: single cell", "Apoptosis: single cell. membrane intact",
                 "Apoptosis: single cell. membrane intact. caspase uses ATP"]
        kept, merged = collapse_text_subset(
            [{"created_sec": s, "text": t} for s, t in zip((100, 160, 290), steps)]
        )
        self.assertEqual([(p["created_sec"], p["text"]) for p in kept], [(100, steps[2])])
        self.assertEqual(merged, {0: 2, 1: 2})

    def test_later_summary_slide_keeps_its_own_time(self):
        pages = [{"created_sec": 100, "text": "Apoptosis: single cell"},
                 {"created_sec": 500, "text": "完全不同的另一页内容"},
                 {"created_sec": 900, "text": "Summary. Apoptosis: single cell. Necrosis: many cells"}]
        kept, _ = collapse_text_subset(pages)
        self.assertEqual([p["created_sec"] for p in kept], [500, 900])

    def test_returning_to_a_slide_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = []
            # Slide A captured twice in a row, then B, then back to A.
            for i, (sec, seed) in enumerate([(60, 1), (90, 1), (600, 2), (3000, 1)], 1):
                pixels = np.random.default_rng(seed).integers(0, 255, (8, 9), dtype=np.uint8)
                path = Path(tmp) / f"{i}.png"
                Image.fromarray(pixels).resize((900, 800), 0).save(path)
                items.append((i, sec, path))
            survivors, _, shown = ocr_fast.deduplicate_slide_images(items)
        results = [SlideOCRResult(i, sec, "x", "done") for i, sec, _ in survivors]
        ocr_fast._record_revisits(results, shown, {})
        self.assertEqual([(r.created_sec, r.revisits) for r in results], [(60, [3000]), (600, [])])

    def test_revisit_marker_is_placed_on_the_timeline(self):
        rows = [{"start": 0, "end": 60, "text": "a"}, {"start": 60, "end": 120, "text": "b"}]
        blocks, _ = body(rows, [slide(1, 0, revisits=[70])])
        self.assertIn("[SLIDE 01 @ 00:01:10]** ↩", blocks[2])


class Joining(unittest.TestCase):
    def test_only_english_clips_are_spaced(self):
        self.assertEqual(join_speech(["the cell.", "Then it", "dies"]), "the cell. Then it dies")
        self.assertEqual(join_speech(["这是", "细胞", "apoptosis", "凋亡"]), "这是细胞apoptosis凋亡")


if __name__ == "__main__":
    unittest.main()
