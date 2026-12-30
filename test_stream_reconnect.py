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
    def test_camera_selection_persists_and_reports_write_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "state", "camera.json")
            selection = cat_detector.CameraSelection(path)
            self.assertEqual(selection.selected, "primary")
            self.assertIn("Reolink", selection.request_switch())
            self.assertTrue(selection.changed.is_set())
            self.assertEqual(selection.take_selection(), "reolink")
            self.assertFalse(selection.changed.is_set())
            self.assertEqual(cat_detector.CameraSelection(path).selected, "reolink")

            with patch.object(cat_detector.os, "replace", side_effect=OSError("disk error")):
                self.assertIn("failed", selection.request_switch())
            self.assertEqual(selection.selected, "reolink")
            self.assertFalse(selection.changed.is_set())
            self.assertEqual(cat_detector.CameraSelection(path).selected, "reolink")

    def test_window_switch_changes_capture_audio_and_finishes_recording(self):
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        first, second = Mock(), Mock()
        for capture in (first, second):
            capture.isOpened.return_value = True
            capture.get.return_value = 30
        model = Mock()
        model.names = {0: "cat"}
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        model.predict.return_value = [result]
        audio_processes = [Mock(), Mock()]
        for process in audio_processes:
            process.poll.return_value = None
        writer = Mock()
        args = cat_detector.build_parser().parse_args([
            "video", "--source", "rtsp://localhost/primary",
            "--alternate-source", "rtsp://localhost/reolink",
            "--max-frames", "3", "--display", "--no-fit-display",
            "--snapshot-dir", "", "--no-auto-record", "--no-record-audio",
            "--no-beep-on-cat",
        ])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(cat_detector, "camera_state_path", return_value=os.path.join(directory, "camera.json")),
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", side_effect=[first, second]) as open_capture,
            patch.object(cat_detector, "read_capture_with_timeout", return_value=(True, frame.copy(), False)),
            patch.object(cat_detector, "start_live_audio_playback", side_effect=audio_processes) as start_audio,
            patch.object(cat_detector, "stop_live_audio_playback") as stop_audio,
            patch.object(cat_detector, "create_video_writer_with_fallback", return_value=(writer, "mp4v", "test")),
            patch.multiple(
                cat_detector,
                resolve_telegram_credentials=Mock(return_value=("token", "42")),
                write_telegram_config=Mock(),
                telegram_command_listener=Mock(),
            ),
            patch.object(cat_detector, "send_telegram_bot_message") as reply,
            patch.object(cat_detector, "notify_telegram_snapshot"),
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector, "filter_person_detections"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch.object(cat_detector.os, "getcwd", return_value=directory),
            patch.multiple(
                cat_detector.cv2,
                namedWindow=Mock(),
                imshow=Mock(),
                waitKey=Mock(side_effect=[0, 0, ord("r"), ord("C"), 0, 0]),
                getWindowProperty=Mock(return_value=1),
                destroyAllWindows=Mock(),
            ),
            patch.object(cat_detector, "_apply_cv2_window_icon"),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cat_detector.detect_video(args)
            self.assertEqual(cat_detector.CameraSelection(os.path.join(directory, "camera.json")).selected, "reolink")

        self.assertEqual([call.args[0] for call in open_capture.call_args_list], [
            "rtsp://localhost/primary", "rtsp://localhost/reolink",
        ])
        self.assertEqual([call.args[0] for call in start_audio.call_args_list], [
            "rtsp://localhost/primary", "rtsp://localhost/reolink",
        ])
        self.assertEqual([call.args[0] for call in stop_audio.call_args_list], audio_processes)
        reply.assert_called_once_with(
            "token", "42", "Video window: Switching to Reolink; connecting to the stream."
        )
        writer.release.assert_called_once()
        first.release.assert_called_once()
        second.release.assert_called_once()

    def test_unavailable_remembered_camera_can_be_switched_back(self):
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        unavailable, primary = Mock(), Mock()
        unavailable.isOpened.return_value = False
        primary.isOpened.return_value = True
        unavailable.get.return_value = primary.get.return_value = 30
        model = Mock()
        model.names = {0: "cat"}
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        model.predict.return_value = [result]
        args = cat_detector.build_parser().parse_args([
            "video", "--source", "rtsp://localhost/primary",
            "--alternate-source", "rtsp://localhost/reolink",
            "--max-frames", "1", "--display", "--no-fit-display",
            "--snapshot-dir", "", "--no-auto-record", "--no-play-audio",
            "--no-beep-on-cat",
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "camera.json")
            selection = cat_detector.CameraSelection(path)
            selection.request_switch()
            with (
                patch.object(cat_detector, "camera_state_path", return_value=path),
                patch.object(cat_detector, "YOLO", return_value=model),
                patch.object(cat_detector.cv2, "VideoCapture", side_effect=[unavailable, primary]) as open_capture,
                patch.object(cat_detector, "read_capture_with_timeout", return_value=(True, frame.copy(), False)),
                patch.object(cat_detector, "resolve_telegram_credentials", return_value=("", "")),
                patch.object(cat_detector, "notify_telegram"),
                patch.object(cat_detector, "notify_telegram_snapshot"),
                patch.object(cat_detector, "print_inference_runtime_info"),
                patch.object(cat_detector, "filter_person_detections"),
                patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
                patch.object(cat_detector, "frame_has_any_class", return_value=False),
                patch.object(cat_detector, "extract_plot_detections", return_value=[]),
                patch.multiple(
                    cat_detector.cv2,
                    namedWindow=Mock(),
                    imshow=Mock(),
                    waitKey=Mock(side_effect=[0, 0, ord("c"), 0, 0]),
                    getWindowProperty=Mock(return_value=1),
                    destroyAllWindows=Mock(),
                ),
                patch.object(cat_detector, "_apply_cv2_window_icon"),
                patch("builtins.input", side_effect=EOFError),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                cat_detector.detect_video(args)
            self.assertEqual(cat_detector.CameraSelection(path).selected, "primary")

        self.assertEqual([call.args[0] for call in open_capture.call_args_list], [
            "rtsp://localhost/reolink", "rtsp://localhost/primary",
        ])
        unavailable.release.assert_called_once()
        primary.release.assert_called_once()

    def test_telegram_switch_discards_frame_from_previous_camera(self):
        old_frame = np.zeros((40, 40, 3), dtype=np.uint8)
        new_frame = np.ones((40, 40, 3), dtype=np.uint8)
        first, second = Mock(), Mock()
        for capture in (first, second):
            capture.isOpened.return_value = True
            capture.get.return_value = 30
        model = Mock()
        model.names = {0: "cat"}
        result = Mock()
        result.boxes = None
        result.plot.return_value = new_frame.copy()
        model.predict.return_value = [result]
        read_started = threading.Event()
        switch_requested = threading.Event()
        new_read_started = threading.Event()
        status_recorded = threading.Event()
        statuses = []

        def listen(args, stop, toggle, snapshot, detection, status, switch, *, toggle_audio):
            if not read_started.wait(2):
                raise RuntimeError("Capture did not start")
            statuses.append(status())
            switch()
            statuses.append(status())
            switch_requested.set()
            if not new_read_started.wait(2):
                raise RuntimeError("Second camera did not start")
            statuses.append(status())
            status_recorded.set()

        def read(capture, timeout):
            if capture is first:
                read_started.set()
                if not switch_requested.wait(2):
                    raise RuntimeError("Camera switch was not requested")
                return True, old_frame, False
            new_read_started.set()
            if not status_recorded.wait(2):
                raise RuntimeError("Second camera status was not recorded")
            return True, new_frame, False

        args = cat_detector.build_parser().parse_args([
            "video", "--source", "rtsp://localhost/primary",
            "--alternate-source", "rtsp://localhost/reolink",
            "--max-frames", "1", "--snapshot-dir", "", "--no-auto-record",
            "--no-play-audio", "--no-beep-on-cat", "--no-telegram-send",
        ])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(cat_detector, "camera_state_path", return_value=os.path.join(directory, "camera.json")),
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", side_effect=[first, second]),
            patch.object(cat_detector, "read_capture_with_timeout", side_effect=read),
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector, "write_telegram_config"),
            patch.object(cat_detector, "telegram_command_listener", side_effect=listen),
            patch.object(cat_detector, "notify_telegram_snapshot"),
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector, "filter_person_detections"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cat_detector.detect_video(args)

        model.predict.assert_called_once()
        self.assertIs(model.predict.call_args.kwargs["source"], new_frame)
        common = "\u2022 Detection: ON\n\u2022 Live Audio: OFF\n\u2022 Telegram Alerts: OFF\n"
        self.assertEqual(statuses, [
            common + "\u2022 Camera: Primary",
            common + "\u2022 Camera: Primary (switch pending)",
            common + "\u2022 Camera: Reolink",
        ])
        first.release.assert_called_once()
        second.release.assert_called_once()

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
        args.telegram_token = args.telegram_chat_id = ""
        original_wait = threading.Event.wait

        def wait_without_backoff(event, timeout=None):
            if timeout is not None and timeout >= 2:
                return event.is_set()
            return original_wait(event, timeout)

        with (
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("", "")),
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

    def test_network_stream_startup_failure_alerts_and_retries_until_connected(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        first, recovered = Mock(), Mock()
        first.isOpened.return_value = False
        recovered.isOpened.return_value = True
        first.get.return_value = recovered.get.return_value = 14
        model = Mock()
        model.names = {0: "cat"}
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        model.predict.return_value = [result]
        args = cat_detector.build_parser().parse_args([
            "video", "--source", "rtsp://user:secret@camera.example/live/main",
            "--max-frames", "1", "--snapshot-dir", "", "--telegram-send",
            "--telegram-config", "alerts.conf", "--display", "--no-play-audio", "--no-beep-on-cat",
        ])
        args.telegram_token = args.telegram_chat_id = ""
        original_wait = threading.Event.wait
        messages = []
        snapshots = []
        messages_sent = threading.Event()

        def wait_without_backoff(event, timeout=None):
            if timeout is not None and (timeout >= 2 or timeout <= 0.1):
                return event.is_set()
            return original_wait(event, timeout)

        def record_message(message_args, message):
            messages.append((message_args, message))
            if len(messages) == 1 and len(snapshots) == 1:
                messages_sent.set()

        def record_snapshot(snapshot_args, snapshot_frame, caption):
            snapshots.append((snapshot_args, snapshot_frame, caption))
            if len(messages) == 1 and len(snapshots) == 1:
                messages_sent.set()

        with (
            patch.multiple(
                cat_detector, YOLO=Mock(return_value=model),
                resolve_telegram_credentials=Mock(return_value=("", "")),
            ),
            patch.object(cat_detector.cv2, "VideoCapture", side_effect=[first, recovered]),
            patch.object(cat_detector, "read_capture_with_timeout", return_value=(True, frame, False)),
            patch.object(threading.Event, "wait", wait_without_backoff),
            patch.object(cat_detector, "send_telegram_message", side_effect=record_message),
            patch.object(cat_detector, "notify_telegram_snapshot", side_effect=record_snapshot),
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector.cv2, "namedWindow"),
            patch.object(cat_detector.cv2, "waitKey", return_value=0),
            patch.object(cat_detector.cv2, "getWindowImageRect", return_value=(0, 0, 1280, 720)),
            patch.object(cat_detector.cv2, "imshow") as imshow,
            patch.object(cat_detector.cv2, "getWindowProperty", return_value=1),
            patch.object(cat_detector.cv2, "destroyAllWindows"),
            patch.object(cat_detector, "size_preview_window"),
            patch.object(cat_detector, "_apply_cv2_window_icon"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cat_detector.detect_video(args)
            self.assertTrue(messages_sent.wait(1))

        first.release.assert_called_once()
        recovered.release.assert_called_once()
        self.assertIn("stream_connect_warning=unable to connect to camera.example/live/main", output.getvalue())
        self.assertIn("stream_reconnected=True", output.getvalue())
        self.assertEqual(imshow.call_count, 2)
        initial_display = imshow.call_args_list[0].args[1]
        self.assertEqual(initial_display.shape, (720, 1280, 3))
        self.assertTrue(np.any(initial_display[:, :, 2] > initial_display[:, :, 1] * 2))
        self.assertEqual([message for _, message in messages], [
            "Stream camera.example/live/main is unavailable at startup; retrying connection.",
        ])
        self.assertEqual(len(snapshots), 1)
        self.assertIs(snapshots[0][1], frame)
        self.assertEqual(
            snapshots[0][2], "Stream camera.example/live/main reconnected."
        )
        self.assertTrue(all(message_args.telegram_config == "alerts.conf" for message_args, _ in messages))
        self.assertNotIn("secret", " ".join(message for _, message in messages))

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
            "video", "--source", "rtsp://localhost/test", "--max-frames", "2",
            "--telegram-send", "--display", "--no-play-audio", "--no-beep-on-cat",
        ])
        args.telegram_token = args.telegram_chat_id = ""
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        model.predict.return_value = [result]
        original_wait = threading.Event.wait

        def wait_without_backoff(event, timeout=None):
            if timeout is not None and (timeout >= 2 or timeout <= 0.1):
                return event.is_set()
            return original_wait(event, timeout)

        messages = []
        snapshots = []
        messages_sent = threading.Event()

        def record_message(message_args, message):
            messages.append((message_args, message))
            if len(messages) == 1 and len(snapshots) == 1:
                messages_sent.set()

        def record_snapshot(snapshot_args, snapshot_frame, caption):
            snapshots.append((snapshot_args, snapshot_frame, caption))
            if len(messages) == 1 and len(snapshots) == 1:
                messages_sent.set()

        with (
            patch.multiple(
                cat_detector, YOLO=Mock(return_value=model),
                resolve_telegram_credentials=Mock(return_value=("", "")),
            ),
            patch.object(cat_detector.cv2, "VideoCapture", side_effect=[first, *failed, recovered]),
            patch.object(cat_detector, "read_capture_with_timeout", side_effect=[
                (True, frame, False),
                *[(False, None, False)] * 15,
                (True, frame, False),
            ]),
            patch.object(threading.Event, "wait", wait_without_backoff),
            patch.object(cat_detector.time, "sleep"),
            patch.object(cat_detector, "send_telegram_message", side_effect=record_message),
            patch.object(cat_detector, "notify_telegram_snapshot", side_effect=record_snapshot),
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector.cv2, "namedWindow"),
            patch.object(cat_detector.cv2, "waitKey", return_value=0),
            patch.object(cat_detector.cv2, "getWindowImageRect", return_value=(0, 0, 1280, 720)),
            patch.object(cat_detector.cv2, "imshow") as imshow,
            patch.object(cat_detector.cv2, "getWindowProperty", return_value=1),
            patch.object(cat_detector.cv2, "destroyAllWindows"),
            patch.object(cat_detector, "size_preview_window"),
            patch.object(cat_detector, "_apply_cv2_window_icon"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cat_detector.detect_video(args)
        self.assertIn("reconnect attempt 21 ", output.getvalue())
        self.assertIn("stream_reconnected=True", output.getvalue())
        self.assertEqual(imshow.call_count, 4)
        self.assertEqual(imshow.call_args_list[0].args[1].shape, (720, 1280, 3))
        self.assertEqual(imshow.call_args_list[2].args[1].shape, (720, 1280, 3))
        self.assertTrue(np.any(
            imshow.call_args_list[2].args[1][:, :, 2] > imshow.call_args_list[2].args[1][:, :, 1] * 2
        ))
        self.assertTrue(messages_sent.wait(1))
        self.assertEqual([message for _, message in messages], [
            "Stream localhost/test connection lost; reconnecting.",
        ])
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0][2], "Stream localhost/test reconnected.")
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
