import contextlib
from datetime import datetime
import io
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cat_detector


SCRIPT = Path(__file__).resolve().with_name("cat_detector.py")


class LoggingTests(unittest.TestCase):
    def test_same_second_logs_do_not_overwrite_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "cat_detector_20261201_052843.log"
            existing.write_text("original", encoding="utf-8")
            first = cat_detector.reserve_timestamped_path(directory, "cat_detector_", "20261201_052843", ".log")
            second = cat_detector.reserve_timestamped_path(directory, "cat_detector_", "20261201_052843", ".log")
            self.assertEqual(Path(first).name, "cat_detector_20261201_052843-2.log")
            self.assertEqual(Path(second).name, "cat_detector_20261201_052843-3.log")
            self.assertEqual(existing.read_text(encoding="utf-8"), "original")

    def test_runs_create_separate_timestamped_logs_with_detector_messages(self):
        model = Mock()
        model.names = {0: "cat"}
        with tempfile.TemporaryDirectory() as temp_dir:
            original_dir = os.getcwd()
            try:
                os.chdir(temp_dir)
                with patch("ultralytics.YOLO", return_value=model), patch.object(
                    sys, "argv", [str(SCRIPT), "batch", "--source", temp_dir]
                ), contextlib.redirect_stdout(io.StringIO()) as console:
                    before = datetime.now()
                    runpy.run_path(str(SCRIPT), run_name="__main__")
                    runpy.run_path(str(SCRIPT), run_name="__main__")
                    after = datetime.now()
                logs = sorted(Path("logs").glob("*.log"))
                self.assertEqual(len(logs), 2)
                for path in logs:
                    match = re.fullmatch(r"cat_detector_(\d{8}_\d{6})(?:-\d+)?\.log", path.name)
                    self.assertIsNotNone(match)
                    started = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
                    self.assertLessEqual(before.replace(microsecond=0), started)
                    self.assertLessEqual(started, after)
                    contents = path.read_text(encoding="utf-8")
                    self.assertIn(f"program_started={started.isoformat(sep=' ', timespec='seconds')}", contents)
                    self.assertIn("INFO: batch_total_images=0", contents)
                    self.assertNotIn("\033[", contents)
                self.assertEqual(console.getvalue().count("INFO: batch_total_images=0"), 2)
            finally:
                os.chdir(original_dir)

    def test_uncaught_error_is_recorded_and_propagated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            original_dir = os.getcwd()
            try:
                os.chdir(temp_dir)
                with patch("ultralytics.YOLO", side_effect=RuntimeError("model failed")), patch.object(
                    sys, "argv", [str(SCRIPT), "batch", "--source", temp_dir]
                ), self.assertRaisesRegex(RuntimeError, "model failed"):
                    runpy.run_path(str(SCRIPT), run_name="__main__")
                logs = list(Path("logs").glob("*.log"))
                self.assertEqual(len(logs), 1)
                self.assertIn("RuntimeError: model failed", logs[0].read_text(encoding="utf-8"))
            finally:
                os.chdir(original_dir)


if __name__ == "__main__":
    unittest.main()
