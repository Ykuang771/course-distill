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

from course_distill import cli, pipeline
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
        self.assertEqual(manifest["run"]["pending"], [4, 5])
        self.assertEqual(manifest["run"]["failed"], [1, 2, 3])
        self.assertTrue(manifest["run"]["finalized"])
        self.assertEqual(len(self.names("ppt_ocr")), 3)

    def test_partial_retry_distinguishes_run_from_unresolved_course_failures(self):
        self.broken = {101, 103}
        self.run_course()
        self.broken.clear()
        self.run_course(lecture_indices=[3])
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(cli.main(["status", "--out", str(self.out)]), 0)
        status = json.loads(stream.getvalue())
        self.assertEqual(status["run"]["completed"], [3])
        self.assertEqual(status["run"]["failed"], [])
        self.assertEqual([f["idx"] for f in status["failed_lectures"]], [1])
        self.assertEqual(status["failed_lectures"][0]["stage"], "audio")
        self.assertNotIn("account", stream.getvalue())

    def test_legacy_diagram_paths_survive_resume_and_batch_alignment(self):
        first = self.run_course(lecture_indices=[1])["lectures"][0]
        sidecar = next((self.out / "_work").glob("*/slides.json"))
        sidecar.unlink()
        again = self.run_course(lecture_indices=[1])["lectures"][0]
        self.assertEqual(first["visual_review_slides"], again["visual_review_slides"])
        pipeline.align_course_dir(self.out / "transcripts", self.out / "ppt_ocr", self.out / "aligned")
        self.assertIn("2.jpg", Path(again["aligned_file"]).read_text(encoding="utf-8"))

    def test_alignment_failure_is_retried_without_retranscribing(self):
        with mock.patch.object(pipeline, "build_aligned_markdown", side_effect=OSError):
            first = self.run_course(lecture_indices=[1])
        self.assertEqual(first["transcript_zip"], "")
        self.assertEqual(first["lectures"][0]["error_stage"], "align")
        again = self.run_course(lecture_indices=[1])
        self.assertEqual(again["lectures"][0]["asr_stats"]["audio_sec"], 3600)
        self.assertEqual(self.fetched, [])
        self.assertEqual(again["failed_lectures"], [])
        self.assertTrue(Path(again["lectures"][0]["aligned_file"]).is_file())

    def test_unavailable_replay_does_not_duplicate_a_lecture_number(self):
        self.run_course()
        self.lectures[1]["has_playback"] = False
        manifest = self.run_course()
        self.assertEqual([r["idx"] for r in manifest["lectures"]], [1, 2, 3, 4])
        self.assertEqual(len(manifest["no_playback_entries"]), 1)
        self.assertEqual(self.fetched, [])
        with zipfile.ZipFile(manifest["transcript_zip"]) as zf:
            self.assertEqual(len(zf.namelist()), 4)

    def test_invalid_selection_preserves_manifest(self):
        self.run_course()
        path = self.out / "manifest.json"
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            self.run_course(lecture_indices=[90])
        self.assertEqual(before, path.read_bytes())

    def test_invalid_subset_never_expands_to_all_or_silently_skips(self):
        for spec in ("5-2", "", ",", "0", "2,-1"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                cli._parse_indices(spec)
        self.assertEqual(cli._parse_indices("3,1-2,2"), [1, 2, 3])
        for indices in ([], [1, 99]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                self.run_course(lecture_indices=indices)
        self.assertFalse(self.fetched)

    def test_damaged_manifest_is_not_overwritten_by_subset(self):
        path = self.out / "manifest.json"
        path.write_text('{"lectures":[', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_course(lecture_indices=[2])
        self.assertEqual(path.read_text(encoding="utf-8"), '{"lectures":[')

    def test_header_only_transcript_is_repaired(self):
        first = self.run_course(lecture_indices=[1])
        transcript = Path(first["lectures"][0]["transcript_file"])
        transcript.write_text("# unfinished\n", encoding="utf-8")
        again = self.run_course(lecture_indices=[1])
        self.assertEqual(self.fetched, [101])
        self.assertEqual(again["failed_lectures"], [])
        self.assertIn("[R001]", transcript.read_text(encoding="utf-8"))

    def test_missing_unselected_transcript_is_reported_before_packaging(self):
        first = self.run_course()
        Path(first["lectures"][0]["transcript_file"]).unlink()
        partial = self.run_course(lecture_indices=[3])
        self.assertEqual(partial["run"]["completed"], [3])
        self.assertEqual([f["idx"] for f in partial["failed_lectures"]], [1])
        self.assertEqual(partial["failed_lectures"][0]["error"], "MissingTranscript")
        self.assertEqual(self.fetched, [])
        repaired = self.run_course(lecture_indices=[1])
        self.assertEqual(self.fetched, [101])
        self.assertEqual(repaired["failed_lectures"], [])
        self.assertIn("全5讲", repaired["transcript_zip"])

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
    def test_same_named_recordings_do_not_share_stale_transcripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            media, out = Path(tmp) / "media", Path(tmp) / "out"
            for name in ("b", "c"):
                (media / name).mkdir(parents=True)
                (media / name / "lecture.wav").write_bytes(b"old")
            with mock.patch.object(pipeline, "_build_asr_engine", return_value=FakeASR()), \
                    mock.patch.object(pipeline, "_decode_local_media_to_pcm", return_value=np.zeros(16000)) as decode, \
                    contextlib.redirect_stdout(io.StringIO()):
                def run():
                    decode.reset_mock()
                    pipeline.ingest_local_course(media_dir=media, out_dir=out, engine_name="cpu")
                    return [c.args[0].parent.name for c in decode.call_args_list]

                self.assertEqual(run(), ["b", "c"])
                self.assertEqual(run(), [])
                (media / "b" / "lecture.wav").write_bytes(b"new recording")
                self.assertEqual(run(), ["b"])
                (media / "a").mkdir()
                (media / "a" / "lecture.wav").write_bytes(b"inserted")
                self.assertIn("a", run())
                self.assertEqual(run(), [])

    def test_status_during_local_run_and_after_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            media = Path(tmp) / "media"
            media.mkdir()
            for name in ("a.wav", "b.wav"):
                (media / name).touch()
            self.assertEqual(pipeline.extraction_status(out)["checkpoint"], "unavailable")
            checkpoints = []

            def decode(path):
                checkpoints.append(pipeline.extraction_status(out)["run"])
                if len(checkpoints) == 1:
                    raise OSError("unreadable")
                return np.zeros(16000, dtype=np.float32)

            args = ["fetch-local", "--media", str(media), "--out", str(out), "--engine", "cpu"]
            with mock.patch.object(pipeline, "_build_asr_engine", return_value=FakeASR()), \
                    mock.patch.object(pipeline, "_decode_local_media_to_pcm", decode), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(args), 1)
                self.assertEqual(cli.main(args), 0)
            self.assertEqual(len(checkpoints), 3)
            self.assertEqual(checkpoints[1]["failed"], [1])
            self.assertEqual(checkpoints[1]["pending"], [2])
            self.assertFalse(checkpoints[1]["finalized"])
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["run"]["completed"], [1, 2])
            self.assertTrue(manifest["run"]["finalized"])
            self.assertEqual(manifest["lectures"][1]["asr_stats"]["audio_sec"], 3600)

    def test_empty_asr_output_is_not_cached_as_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.txt"
            with self.assertRaises(ValueError):
                pipeline._write_anchored_transcript(
                    path, lecture_idx=1, date="local", sub_id="1", title="a", teacher="b", rows=[]
                )
            self.assertFalse(path.exists())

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
