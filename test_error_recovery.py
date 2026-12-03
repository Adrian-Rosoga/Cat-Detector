import contextlib
import io
import itertools
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import cat_detector


class TelegramRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(telegram_send=True, telegram_config="")

    def test_connection_errors_are_retried_and_success_stops_retries(self):
        error = subprocess.CalledProcessError(
            1, "telegram-send",
            stderr="Traceback (most recent call last):\ntelegram.error.NetworkError: httpx.ConnectError: ",
        )
        with (
            patch.object(cat_detector.subprocess, "run", side_effect=[error, error, Mock()]) as run,
            patch.object(cat_detector.time, "sleep") as sleep,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cat_detector.send_snapshot_via_telegram(self.args, "snapshot.jpg", True, ["cat"])
        self.assertEqual(run.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])
        self.assertEqual(run.call_args.kwargs["timeout"], 45)
        self.assertIn("telegram_send_warning=telegram.error.NetworkError: httpx.ConnectError:", output.getvalue())
        self.assertNotIn("Traceback", output.getvalue())
        self.assertNotIn("telegram_send_error=", output.getvalue())

    def test_exhausted_connection_retries_report_snapshot(self):
        error = subprocess.CalledProcessError(
            1, "telegram-send", stderr="telegram.error.NetworkError: httpx.ConnectError:"
        )
        with (
            patch.object(cat_detector.subprocess, "run", side_effect=error) as run,
            patch.object(cat_detector.time, "sleep"),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cat_detector.send_snapshot_via_telegram(self.args, "snapshot.jpg", True)
        self.assertEqual(run.call_count, 3)
        self.assertIn("telegram_send_error=telegram.error.NetworkError: httpx.ConnectError:", output.getvalue())
        self.assertIn("snapshot=snapshot.jpg", output.getvalue())

    def test_other_failures_are_reported_without_retry(self):
        cases = [
            (subprocess.CalledProcessError(1, "telegram-send", output="Error: Connection timed out"),
             "Error: Connection timed out; delivery unknown"),
            (subprocess.CalledProcessError(7, "telegram-send"), "exit code 7 with no output"),
            (subprocess.TimeoutExpired("telegram-send", 45), "delivery unknown"),
            (FileNotFoundError(), "command not found"),
            (PermissionError("access denied"), "could not run telegram-send: access denied"),
        ]
        for error, expected in cases:
            with (
                self.subTest(error=error),
                patch.object(cat_detector.subprocess, "run", side_effect=error) as run,
                patch.object(cat_detector.time, "sleep") as sleep,
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                cat_detector.send_snapshot_via_telegram(self.args, "snapshot.jpg", True)
            run.assert_called_once()
            sleep.assert_not_called()
            self.assertIn(expected, output.getvalue())
            self.assertIn("snapshot=snapshot.jpg", output.getvalue())


class AudioRecoveryTests(unittest.TestCase):
    def test_failed_audio_pump_is_visible_and_stopped(self):
        process = Mock()
        process.poll.return_value = None
        sounddevice = Mock()
        sounddevice.RawOutputStream.side_effect = OSError("There is no driver installed on your system.")
        player = cat_detector.FFmpegPipeAudioPlayer("source", "ffmpeg", 0)
        with (
            patch.object(cat_detector, "sd", sounddevice),
            patch.object(cat_detector.subprocess, "Popen", return_value=process),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            player.start()
            player._thread.join(timeout=2)
            self.assertEqual(player.poll(), 1)
            player.stop()
        self.assertIn("live_audio_warning=ffmpeg pipe playback failed", output.getvalue())
        process.wait.assert_called_once()

    def test_video_restarts_failed_audio_after_cleaning_up(self):
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 30
        model = Mock()
        model.names = {0: "cat"}
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        model.predict.return_value = [result]
        failed, recovered = Mock(), Mock()
        failed.poll.return_value = 1
        recovered.poll.return_value = None
        order = Mock()
        order.attach_mock(Mock(side_effect=[failed, recovered]), "start")
        order.attach_mock(Mock(), "stop")
        args = cat_detector.build_parser().parse_args([
            "video", "--source", "test", "--max-frames", "2", "--snapshot-dir", "",
            "--no-auto-record", "--no-beep-on-cat",
        ])
        clock = itertools.count(100, 31)
        with (
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
            patch.object(cat_detector, "read_capture_with_timeout", return_value=(True, frame, False)),
            patch.object(cat_detector, "start_live_audio_playback", order.start),
            patch.object(cat_detector, "stop_live_audio_playback", order.stop),
            patch.object(cat_detector.time, "monotonic", side_effect=lambda: next(clock)),
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cat_detector.detect_video(args)
        self.assertEqual([call[0] for call in order.mock_calls], ["start", "stop", "start", "stop"])
        self.assertIs(order.mock_calls[1].args[0], failed)
        self.assertIs(order.mock_calls[3].args[0], recovered)
        self.assertIn("live_audio_started=True", output.getvalue())


if __name__ == "__main__":
    unittest.main()
