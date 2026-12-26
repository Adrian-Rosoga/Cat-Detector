import contextlib
from datetime import datetime
import io
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import cat_detector


SCRIPT = Path(__file__).resolve().with_name("cat_detector.py")


class LoggingTests(unittest.TestCase):
    def test_single_instance_rejects_another_process_and_recovers_after_crash(self):
        name = f"CatDetector-test-{uuid4().hex}"
        script = (
            "import os, sys, cat_detector; "
            "cat_detector.SINGLE_INSTANCE_NAME = sys.argv[1]; "
            "guard = cat_detector.single_instance_guard(); guard.__enter__(); "
            "print('ready', flush=True); sys.stdin.readline(); os._exit(7)"
        )
        child = subprocess.Popen(
            [sys.executable, "-u", "-c", script, name],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            with (
                patch.object(cat_detector, "SINGLE_INSTANCE_NAME", name),
                patch.object(sys, "argv", [str(SCRIPT), "batch", "--source", "."]),
                patch.object(cat_detector, "detect_batch") as detect,
                contextlib.redirect_stdout(io.StringIO()) as console,
            ):
                with self.assertRaises(SystemExit) as exit_error:
                    cat_detector.main()
                self.assertEqual(exit_error.exception.code, cat_detector.ALREADY_RUNNING_EXIT_CODE)
                self.assertIn("Cat Detector is already running", console.getvalue())
                detect.assert_not_called()
                child.stdin.write("\n")
                child.stdin.flush()
                child.wait(timeout=10)
                self.assertEqual(child.returncode, 7)
                with cat_detector.single_instance_guard():
                    pass
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    with cat_detector.single_instance_guard():
                        raise RuntimeError("test failure")
                with cat_detector.single_instance_guard():
                    pass
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=10)
            if os.name != "nt":
                lock_path = Path("/tmp") / f"{name}.lock"
                if lock_path.exists():
                    lock_path.unlink()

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
