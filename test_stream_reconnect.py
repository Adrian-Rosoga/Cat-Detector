import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

import cat_detector


class StreamReconnectTests(unittest.TestCase):
    def test_timed_out_capture_is_released_only_after_read_returns(self):
        started = threading.Event()
        finish = threading.Event()
        released = threading.Event()
        capture = Mock()

        def read():
            started.set()
            finish.wait()
            return False, None

        capture.read.side_effect = read
        capture.release.side_effect = released.set
        try:
            self.assertEqual(cat_detector.read_capture_with_timeout(capture, 0.1), (False, None, True))
            self.assertTrue(started.is_set())
            capture.release.assert_not_called()
        finally:
            finish.set()
        self.assertTrue(released.wait(2))
        capture.release.assert_called_once()

    def test_read_exception_is_reported_to_caller(self):
        capture = Mock()
        capture.read.side_effect = RuntimeError("decoder failed")
        with self.assertRaisesRegex(RuntimeError, "decoder failed"):
            cat_detector.read_capture_with_timeout(capture, 1)
        capture.release.assert_not_called()

    def test_video_reconnect_does_not_release_timed_out_capture(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        first, recovered = Mock(), Mock()
        first.isOpened.return_value = recovered.isOpened.return_value = True
        first.get.return_value = 14
        model = Mock()
        model.names = {0: "cat"}
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        model.predict.return_value = [result]
        args = cat_detector.build_parser().parse_args([
            "video", "--source", "rtsp://localhost/test", "--max-frames", "1",
            "--no-play-audio", "--no-beep-on-cat",
        ])
        original_wait = threading.Event.wait

        def wait_without_backoff(event, timeout=None):
            if timeout is not None and timeout >= 2:
                return event.is_set()
            return original_wait(event, timeout)

        with (
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", side_effect=[first, recovered]),
            patch.object(cat_detector, "read_capture_with_timeout", side_effect=[
                (False, None, True), (True, frame, False)
            ]),
            patch.object(threading.Event, "wait", wait_without_backoff),
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cat_detector.detect_video(args)
        first.release.assert_not_called()
        recovered.release.assert_called_once()
        self.assertIn("stream_read_warning=cap.read() timed out", output.getvalue())

    def test_network_stream_recovers_after_more_than_twenty_attempts(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        first = Mock()
        first.isOpened.return_value = True
        first.get.return_value = 14
        first.read.return_value = (False, None)
        failed = [Mock() for _ in range(20)]
        for capture in failed:
            capture.isOpened.return_value = False
        recovered = Mock()
        recovered.isOpened.return_value = True
        recovered.read.return_value = (True, frame)
        model = Mock()
        model.names = {0: "cat"}
        args = cat_detector.build_parser().parse_args([
            "video", "--source", "rtsp://localhost/test", "--max-frames", "1",
            "--frame-skip", "1", "--no-play-audio", "--no-beep-on-cat",
        ])
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        model.predict.return_value = [result]
        original_wait = threading.Event.wait

        def wait_without_backoff(event, timeout=None):
            if timeout is not None and timeout >= 2:
                return event.is_set()
            return original_wait(event, timeout)

        with (
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", side_effect=[first, *failed, recovered]),
            patch.object(cat_detector, "read_capture_with_timeout", side_effect=[
                *[(False, None, False)] * 15, (True, frame, False)
            ]),
            patch.object(threading.Event, "wait", wait_without_backoff),
            patch.object(cat_detector.time, "sleep"),
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cat_detector.detect_video(args)
        self.assertIn("reconnect attempt 21 ", output.getvalue())
        self.assertIn("stream_reconnected=True", output.getvalue())
        recovered.release.assert_called_once()

    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_launcher_restarts_after_error_and_stops_after_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copy(Path(__file__).with_name("detect_cat.bat"), root)
            (root / "cat_detector.py").write_text(
                "from pathlib import Path\n"
                "import sys\n"
                "marker = Path('runs.txt')\n"
                "count = int(marker.read_text()) + 1 if marker.exists() else 1\n"
                "marker.write_text(str(count))\n"
                "sys.exit(42 if count == 1 else 0)\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
            started = time.monotonic()
            completed = subprocess.run(
                [os.environ["COMSPEC"], "/d", "/c", str(root / "detect_cat.bat")],
                cwd=root, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=40,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout)
            self.assertIn("exited with code 42", completed.stdout)
            self.assertEqual((root / "runs.txt").read_text(), "2")
            self.assertGreaterEqual(time.monotonic() - started, 14)


if __name__ == "__main__":
    unittest.main()
