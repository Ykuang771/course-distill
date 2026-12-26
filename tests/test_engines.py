"""Engine selection and speech language."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from course_distill import hardware, pipeline, setup_wizard
from course_distill.engines.asr_whisper import FastWhisperASR, glossary_prompt


def as_mac():
    fake = types.SimpleNamespace(system=lambda: "Darwin", machine=lambda: "arm64")
    return (
        mock.patch.object(hardware, "platform", fake),
        mock.patch.object(hardware, "_probe_nvidia_smi", lambda: ("", 0.0, "")),
        mock.patch.object(hardware, "_probe_ram_gb", lambda: 16.0),
        mock.patch.dict(sys.modules, {"mlx": types.ModuleType("mlx"), "mlx.core": types.ModuleType("mlx.core")}),
    )


class AppleSilicon(unittest.TestCase):
    def setUp(self):
        for patcher in as_mac():
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_never_recommends_the_cuda_only_engine(self):
        hw = hardware.detect_hardware(use_saved_override=False)
        self.assertEqual((hw.tier, hw.recommended_asr_engine), ("tier4_apple_silicon", "sensevoice-onnx"))
        self.assertFalse(any("mlx" in c for c in setup_wizard.build_install_plan(hw)["commands"]))

    def test_ignores_qwen_saved_by_an_older_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "hardware_profile.json"
            saved.write_text(json.dumps({"recommended_asr_engine": "qwen3-asr-1.7b", "ocr_workers": 3}))
            with mock.patch.object(hardware, "PROFILE_PATH", saved):
                hw = hardware.detect_hardware()
        self.assertEqual((hw.recommended_asr_engine, hw.ocr_workers), ("sensevoice-onnx", 3))


class Whisper(unittest.TestCase):
    hw = types.SimpleNamespace(whisper_batch_size=4)

    def test_language_is_passed_through(self):
        with mock.patch("importlib.util.find_spec", return_value=object()):
            for given, expected in ((None, None), ("auto", None), ("en", "en"), ("zh", "zh")):
                self.assertEqual(pipeline._build_asr_engine("whisper-turbo", self.hw, given).language, expected)

    def test_missing_package_fails_before_any_download(self):
        with mock.patch("importlib.util.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "whisper"):
                pipeline._build_asr_engine("whisper-turbo", self.hw)

    def test_english_prompt_has_no_chinese_lead_in(self):
        self.assertEqual(glossary_prompt(["Lamin A", "progeria"], "en"), "Lamin A, progeria")
        self.assertTrue(glossary_prompt(["Lamin A"], "zh").startswith("课程专业术语"))

    def test_english_segments_are_spaced_and_timed(self):
        segs = [types.SimpleNamespace(start=s, end=s + 50, text=t) for s, t in ((0, " The cell"), (50, " dies."), (100, " Next"))]
        asr = FastWhisperASR(language="en")
        asr._pipe = mock.Mock()
        asr._pipe.transcribe.return_value = (iter(segs), None)
        rows, _ = asr.transcribe_pcm(np.zeros(16000 * 150, dtype=np.float32))
        self.assertEqual([(r["start"], r["end"], r["text"]) for r in rows], [(0, 100, "The cell dies."), (100, 150, "Next")])
        self.assertEqual([len(r["segments"]) for r in rows], [2, 1])


if __name__ == "__main__":
    unittest.main()
