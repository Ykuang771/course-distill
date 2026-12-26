"""Course runs: failure isolation, incremental updates and caching (all I/O faked)."""
import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from course_distill import pipeline
from course_distill.accounts import AccountConfig
from course_distill.engines.ocr_fast import SlideOCRResult, courseware_output_names


def lecture(day, playable=True):
    return {"sub_id": 100 + day, "date": f"2026-03-{day:02d}", "sub_title": "t", "has_playback": playable}


class FakeASR:
    def transcribe_pcm(self, samples, terms=None):
        row = {"start": 0, "end": 60, "text": "hello"}
        return [row], {"blocks": 1, "elapsed_sec": 1, "speed_x": 60, "audio_sec": 3600}

    def unload(self):
        pass


class CourseRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.lectures = [lecture(d) for d in range(1, 6)]
        self.broken: set[int] = set()
        self.fetched: list[int] = []
        client = mock.Mock()
        client.get_course_detail.side_effect = lambda _cid: {"title": "Bio", "teacher": "x", "lectures": self.lectures}
        slides = [SlideOCRResult(i, i * 10, f"slide {i}", "done", f"{i}.jpg", i == 2) for i in range(1, 5)]
        for name, fake in {
            "create_icourse_client": lambda _acc: (None, client),
            "_build_asr_engine": lambda *a, **k: FakeASR(),
            "_download_ppt_images": lambda *a, **k: [],
            "ocr_slide_images": lambda *a, **k: (slides, {"total": 4}),
            "_fetch_audio_pcm": self.fetch_audio,
        }.items():
            patcher = mock.patch.object(pipeline, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def fetch_audio(self, _client, _course, sub_id, work_dir):
        if int(sub_id) in self.broken:
            raise RuntimeError("https://cdn.example/x?t=signed")
        self.fetched.append(int(sub_id))
        path = work_dir / "a.raw"
        np.zeros(16000, dtype=np.float32).tofile(path)
        return path, {}

    def run_course(self, **kwargs):
        self.fetched.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.ingest_icourse_course(
                account=AccountConfig("account1", "x", "y"), course_id="1", out_dir=self.out, engine_name="cpu", **kwargs
            )
        return json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))

    def names(self, folder):
        return sorted(p.name for p in (self.out / folder).iterdir())

    def test_one_failed_lecture_does_not_stop_the_course(self):
        self.broken = {103}
        manifest = self.run_course()
        self.assertEqual(self.fetched, [101, 102, 104, 105])
        self.assertEqual([f["idx"] for f in manifest["failed_lectures"]], [3])
        self.assertNotIn("signed", json.dumps(manifest))
        with zipfile.ZipFile(manifest["transcript_zip"]) as zf:
            self.assertEqual(len(zf.namelist()), 4)

        self.broken = set()
        manifest = self.run_course()
        self.assertEqual(self.fetched, [103])
        self.assertEqual(manifest["failed_lectures"], [])
        # Slides were OCRed before the audio failed; the retry must still know the diagram page.
        self.assertEqual([s["path"] for s in manifest["lectures"][2]["visual_review_slides"]], ["2.jpg"])

    def test_stops_when_everything_fails(self):
        self.broken = {101, 102, 103, 104, 105}
        manifest = self.run_course()
        self.assertTrue(manifest["stopped_early"])
        self.assertEqual(len(manifest["failed_lectures"]), 3)
        self.assertEqual(manifest["transcript_zip"], "")

    def test_incremental_run_keeps_the_other_lectures(self):
        full = self.run_course()
        self.lectures.append(lecture(6))
        manifest = self.run_course(lecture_indices=[5, 6])
        self.assertEqual(self.fetched, [106])
        self.assertEqual([r["idx"] for r in manifest["lectures"]], [1, 2, 3, 4, 5, 6])
        self.assertEqual(manifest["lectures"][:4], full["lectures"][:4])
        self.assertIn("全6讲", manifest["transcript_zip"])

    def test_cached_lecture_keeps_review_slides_and_stats(self):
        first = self.run_course()["lectures"][0]
        again = self.run_course()["lectures"][0]
        self.assertEqual(self.fetched, [])
        self.assertEqual(again["visual_review_slides"], first["visual_review_slides"])
        self.assertEqual(again["asr_stats"]["audio_sec"], 3600)
        self.assertEqual(again["anomalies"], first["anomalies"])

    def test_replay_added_later_only_processes_the_new_lecture(self):
        self.lectures = [lecture(1), lecture(2, playable=False), lecture(3), lecture(4)]
        self.run_course()
        self.lectures = [lecture(d) for d in range(1, 5)]
        manifest = self.run_course()
        self.assertEqual(self.fetched, [102])
        expected = [f"{d:02d}_2026-03-{d:02d}_sid{100 + d}" for d in range(1, 5)]
        self.assertEqual(self.names("transcripts"), [f"{e}.txt" for e in expected])
        self.assertEqual(self.names("aligned"), [f"{e}_aligned.md" for e in expected])
        self.assertTrue((self.out / "transcripts" / f"{expected[3]}.txt").read_text(encoding="utf-8").startswith("# 第 04 讲"))
        self.assertTrue(all(Path(r["transcript_file"]).is_file() for r in manifest["lectures"]))


class LocalRun(unittest.TestCase):
    def test_unreadable_file_is_reported_and_skipped(self):
        def decode(path):
            if path.stem == "bad":
                raise OSError("corrupt")
            return np.zeros(16000, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "media"
            media.mkdir()
            for name in ("bad.mp4", "good.mp4"):
                (media / name).touch()
            with mock.patch.object(pipeline, "_build_asr_engine", lambda *a, **k: FakeASR()), \
                    mock.patch.object(pipeline, "_decode_local_media_to_pcm", decode), \
                    contextlib.redirect_stdout(io.StringIO()):
                manifest = pipeline.ingest_local_course(media_dir=media, out_dir=Path(tmp) / "out", engine_name="cpu")
        self.assertEqual([f["idx"] for f in manifest["failed_lectures"]], [1])
        self.assertIn("全1讲", manifest["transcript_zip"])


class CoursewareNames(unittest.TestCase):
    def test_same_named_files_get_distinct_outputs(self):
        files = [Path(p) for p in ("a/ch1.pdf", "a/ch1.pptx", "b/CH1.pdf", "intro.pdf", "notes.txt")]
        names = courseware_output_names(files)
        self.assertEqual(list(names.values()), ["ch1.pdf.md", "ch1.pptx.md", "CH1.pdf_2.md", "intro.md"])


if __name__ == "__main__":
    unittest.main()
