import contextlib
import io
import itertools
import json
import os
import subprocess
import tempfile
import threading
from datetime import datetime
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import cat_detector


class TelegramRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(telegram_send=True, telegram_config="")

    def test_text_alert_uses_the_configured_chat(self):
        self.args.telegram_config = "alerts.conf"
        with patch.object(cat_detector.subprocess, "run") as run:
            cat_detector.send_telegram_message(self.args, "Stream camera/live reconnected.")
        run.assert_called_once_with(
            ["telegram-send", "--timeout", "40", "--config", "alerts.conf", "Stream camera/live reconnected."],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_snapshot_alert_uses_custom_caption_and_config(self):
        self.args.telegram_config = "alerts.conf"
        with patch.object(cat_detector.subprocess, "run") as run:
            cat_detector.send_snapshot_via_telegram(
                self.args, "snapshot.jpg", False, caption="Stream camera/live reconnected."
            )
        run.assert_called_once_with(
            [
                "telegram-send", "--timeout", "40", "--config", "alerts.conf", "-i", "snapshot.jpg",
                "--caption", "Stream camera/live reconnected.",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_frame_alert_sends_a_temporary_photo_and_removes_it(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        written_path = []

        def save_frame(path, image):
            written_path.append(path)
            with open(path, "wb") as snapshot_file:
                snapshot_file.write(b"snapshot")
            return True

        with (
            patch.object(cat_detector.cv2, "imwrite", side_effect=save_frame),
            patch.object(cat_detector, "send_snapshot_via_telegram") as send_snapshot,
        ):
            cat_detector.send_frame_via_telegram(
                self.args, frame, "Stream camera/live reconnected."
            )
        send_snapshot.assert_called_once_with(
            self.args,
            written_path[0],
            False,
            caption="Stream camera/live reconnected.",
        )
        self.assertFalse(os.path.exists(written_path[0]))

    def test_snapshot_commands_are_case_insensitive_and_authorized(self):
        args = SimpleNamespace(telegram_send=False)
        stop = threading.Event()
        requests = []

        def request_snapshot():
            requests.append(True)
            if len(requests) == 3:
                stop.set()

        def response(updates):
            return io.BytesIO(json.dumps({"ok": True, "result": updates}).encode())

        def update(update_id, chat_id, text):
            return {"update_id": update_id, "message": {"chat": {"id": chat_id}, "text": text}}

        with (
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector.urllib.request, "urlopen", side_effect=[
                response([update(1, 42, "p")]),
                response([]),
                response([
                    update(2, 99, "p"),
                    update(3, 42, "p"),
                    update(4, 42, "P"),
                    update(5, 42, "/P"),
                ]),
            ]) as urlopen,
        ):
            toggle = Mock()
            cat_detector.telegram_command_listener(args, stop, toggle, request_snapshot)

        self.assertEqual(len(requests), 3)
        toggle.assert_not_called()
        self.assertFalse(args.telegram_send)
        self.assertIn(b"timeout=0", urlopen.call_args_list[0].args[0].data)
        self.assertIn(b"timeout=20", urlopen.call_args_list[2].args[0].data)

    def test_detection_commands_toggle_detection_case_insensitively(self):
        args = SimpleNamespace(telegram_send=False)
        stop = threading.Event()
        states = [True]

        def toggle_detection():
            states[0] = not states[0]
            if states[0]:
                stop.set()
            return states[0]

        def response(updates):
            return io.BytesIO(json.dumps({"ok": True, "result": updates}).encode())

        commands = [
            {"update_id": 1, "message": {"chat": {"id": 42}, "text": "D"}},
            {"update_id": 2, "message": {"chat": {"id": 42}, "text": "/D"}},
        ]
        with (
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector.urllib.request, "urlopen", side_effect=[
                response([]), response(commands),
            ]),
            patch.object(cat_detector, "send_telegram_bot_message") as reply,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cat_detector.telegram_command_listener(
                args, stop, Mock(), Mock(), toggle_detection
            )

        self.assertEqual(reply.call_args_list, [
            unittest.mock.call("token", "42", "Detection is off."),
            unittest.mock.call("token", "42", "Detection is on."),
        ])
        self.assertIn("detection_enabled=off", output.getvalue())
        self.assertIn("detection_enabled=on", output.getvalue())

    def test_audio_commands_are_case_insensitive_and_authorized(self):
        args = SimpleNamespace(telegram_send=False)
        stop = threading.Event()

        def response(updates):
            return io.BytesIO(json.dumps({"ok": True, "result": updates}).encode())

        commands = [
            {"update_id": 1, "message": {"chat": {"id": 99}, "text": "a"}},
            {"update_id": 2, "message": {"chat": {"id": 42}, "text": "A"}},
            {"update_id": 3, "message": {"chat": {"id": 42}, "text": "/a"}},
            {"update_id": 4, "message": {"chat": {"id": 42}, "text": "/A"}},
        ]
        toggle_audio = Mock(side_effect=[False, True, False])

        def send_reply(*args):
            if reply.call_count == 3:
                stop.set()

        with (
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector.urllib.request, "urlopen", side_effect=[
                response([]), response(commands),
            ]),
            patch.object(cat_detector, "send_telegram_bot_message", side_effect=send_reply) as reply,
        ):
            cat_detector.telegram_command_listener(
                args, stop, Mock(), Mock(), toggle_audio=toggle_audio,
            )

        self.assertEqual(toggle_audio.call_count, 3)
        self.assertEqual([call.args[2] for call in reply.call_args_list], [
            "Live audio is off.", "Live audio is on.", "Live audio is off.",
        ])
        self.assertFalse(args.telegram_send)

    def test_video_audio_commands_control_playback_in_video_loop(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 30
        model = Mock()
        model.names = {0: "cat"}
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        model.predict.return_value = [result]
        processes = [Mock(), Mock()]
        for process in processes:
            process.poll.return_value = None
        first_read = threading.Event()
        off_requested = threading.Event()
        second_read = threading.Event()
        on_requested = threading.Event()
        states = []
        statuses = []
        reads = []

        def listen(args, stop, toggle, snapshot, detection, status, *, toggle_audio):
            if first_read.wait(2):
                statuses.append(status())
                states.append(toggle_audio())
                statuses.append(status())
                off_requested.set()
            if second_read.wait(2):
                states.append(toggle_audio())
                statuses.append(status())
                detection()
                toggle()
                statuses.append(status())
                detection()
                toggle()
                on_requested.set()

        def read_frame(*args):
            reads.append((start_audio.call_count, stop_audio.call_count))
            if len(reads) == 1:
                first_read.set()
                if not off_requested.wait(2):
                    raise RuntimeError("Audio off was not requested")
            elif len(reads) == 2:
                second_read.set()
                if not on_requested.wait(2):
                    raise RuntimeError("Audio on was not requested")
            return True, frame.copy(), False

        args = cat_detector.build_parser().parse_args([
            "video", "--source", "test", "--max-frames", "3", "--snapshot-dir", "",
            "--no-auto-record", "--no-beep-on-cat", "--no-telegram-send",
        ])
        with (
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
            patch.object(cat_detector, "read_capture_with_timeout", side_effect=read_frame),
            patch.object(cat_detector, "start_live_audio_playback", side_effect=processes) as start_audio,
            patch.object(cat_detector, "stop_live_audio_playback") as stop_audio,
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector, "write_telegram_config"),
            patch.object(cat_detector, "telegram_command_listener", side_effect=listen),
            patch.object(cat_detector, "send_telegram_bot_message") as reply,
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector, "filter_person_detections"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cat_detector.detect_video(args)

        self.assertEqual(states, [False, True])
        self.assertEqual(statuses, [
            "\u2022 Detection: ON\n\u2022 Live Audio: ON\n\u2022 Telegram Alerts: OFF",
            "\u2022 Detection: ON\n\u2022 Live Audio: OFF\n\u2022 Telegram Alerts: OFF",
            "\u2022 Detection: ON\n\u2022 Live Audio: ON\n\u2022 Telegram Alerts: OFF",
            "\u2022 Detection: OFF\n\u2022 Live Audio: ON\n\u2022 Telegram Alerts: ON",
        ])
        self.assertEqual(reads, [(1, 0), (1, 1), (2, 1)])
        self.assertEqual([call.args[0] for call in stop_audio.call_args_list], processes)
        reply.assert_not_called()

    def test_window_controls_notify_even_when_alerts_are_disabled(self):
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
        processes = [Mock(), Mock()]
        for process in processes:
            process.poll.return_value = None
        args = cat_detector.build_parser().parse_args([
            "video", "--source", "test", "--max-frames", "6", "--display",
            "--no-fit-display", "--snapshot-dir", "", "--no-auto-record", "--no-beep-on-cat",
            "--no-telegram-send",
        ])
        with (
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
            patch.object(cat_detector, "read_capture_with_timeout", return_value=(True, frame, False)),
            patch.object(cat_detector, "start_live_audio_playback", side_effect=processes) as start_audio,
            patch.object(cat_detector, "stop_live_audio_playback") as stop_audio,
            patch.multiple(
                cat_detector,
                resolve_telegram_credentials=Mock(return_value=("token", "42")),
                write_telegram_config=Mock(),
                telegram_command_listener=Mock(),
            ),
            patch.object(cat_detector, "send_telegram_bot_message") as reply,
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector, "filter_person_detections"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch.object(cat_detector, "draw_watermark_q", wraps=cat_detector.draw_watermark_q) as watermark,
            patch.multiple(cat_detector.cv2, namedWindow=Mock(), imshow=Mock()),
            patch.object(cat_detector.cv2, "waitKey", side_effect=[
                0, 0, ord("a"), ord("t"), ord("t"), ord("A"), ord("d"), ord("D"),
            ]),
            patch.object(cat_detector.cv2, "getWindowProperty", return_value=1),
            patch.object(cat_detector.cv2, "destroyAllWindows"),
            patch.object(cat_detector, "_apply_cv2_window_icon"),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cat_detector.detect_video(args)

        self.assertEqual(start_audio.call_count, 2)
        self.assertEqual([call.args[0] for call in stop_audio.call_args_list], processes)
        self.assertEqual(
            [(call.args[1], call.args[2]) for call in watermark.call_args_list],
            [(True, False), (False, False), (False, True), (False, False), (True, False), (True, False)],
        )
        self.assertTrue(all(
            call.kwargs == {
                "default_live_audio_enabled": True, "default_telegram_enabled": False,
                "recording_enabled": False,
            }
            for call in watermark.call_args_list
        ))
        self.assertEqual([call.args for call in reply.call_args_list], [
            ("token", "42", "Video window: Live audio is off."),
            ("token", "42", "Video window: Telegram alerts are on."),
            ("token", "42", "Video window: Telegram alerts are off."),
            ("token", "42", "Video window: Live audio is on."),
            ("token", "42", "Video window: Detection is off."),
            ("token", "42", "Video window: Detection is on."),
        ])

    def test_camera_commands_are_case_insensitive_and_authorized(self):
        args = SimpleNamespace(telegram_send=False)
        stop = threading.Event()

        def response(updates):
            return io.BytesIO(json.dumps({"ok": True, "result": updates}).encode())

        commands = [
            {"update_id": 1, "message": {"chat": {"id": 99}, "text": "c"}},
            {"update_id": 2, "message": {"chat": {"id": 42}, "text": "C"}},
            {"update_id": 3, "message": {"chat": {"id": 42}, "text": "/c"}},
        ]
        switch = Mock(side_effect=["Switching to Reolink.", "Switching to Primary."])

        def send_reply(*args):
            if reply.call_count == 2:
                stop.set()

        with (
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector.urllib.request, "urlopen", side_effect=[
                response([]), response(commands),
            ]),
            patch.object(cat_detector, "send_telegram_bot_message", side_effect=send_reply) as reply,
        ):
            cat_detector.telegram_command_listener(
                args, stop, Mock(), Mock(), Mock(), Mock(), switch,
            )

        self.assertEqual(switch.call_count, 2)
        self.assertEqual(
            [call.args[2] for call in reply.call_args_list],
            ["Switching to Reolink.", "Switching to Primary."],
        )

    def test_help_command_lists_detection_and_telegram_toggles(self):
        args = SimpleNamespace(telegram_send=False)
        stop = threading.Event()

        def response(updates):
            return io.BytesIO(json.dumps({"ok": True, "result": updates}).encode())

        commands = [
            {"update_id": 1, "message": {"chat": {"id": 42}, "text": "h"}},
            {"update_id": 2, "message": {"chat": {"id": 42}, "text": "H"}},
        ]

        def stop_after_replies(*args):
            if reply.call_count == 2:
                stop.set()

        with (
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector.urllib.request, "urlopen", side_effect=[
                response([]), response(commands),
            ]),
            patch.object(
                cat_detector, "send_telegram_bot_message",
                side_effect=stop_after_replies,
            ) as reply,
        ):
            cat_detector.telegram_command_listener(args, stop, Mock(), Mock())

        expected_help = (
            "Command helper (case-insensitive):\n\n"
            "h - Show this helper (/h also works).\n"
            "d - Toggle detection on/off; the preview stays visible.\n"
            "a - Toggle live audio on/off (/a also works).\n"
            "q - Report detection, live audio, Telegram alerts, and camera status (/q also works).\n"
            "c - Switch cameras when a second source is configured (/c also works).\n"
            "t - Toggle Telegram alerts on/off (/t and /telegram also work).\n"
            "p - Send the latest camera frame as a photo (/p also works)."
        )
        self.assertEqual(reply.call_count, 2)
        self.assertTrue(all(call.args[2] == expected_help for call in reply.call_args_list))

    def test_unknown_commands_and_regular_text_reply_with_helper(self):
        args = SimpleNamespace(telegram_send=False)
        stop = threading.Event()

        def response(updates):
            return io.BytesIO(json.dumps({"ok": True, "result": updates}).encode())

        commands = [
            {"update_id": 1, "message": {"chat": {"id": 42}, "text": "/unsupported"}},
            {"update_id": 2, "message": {"chat": {"id": 42}, "text": "x"}},
            {"update_id": 3, "message": {"chat": {"id": 42}, "text": "hello there"}},
        ]

        def stop_after_replies(*args):
            if reply.call_count == 2:
                stop.set()

        with (
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector.urllib.request, "urlopen", side_effect=[
                response([]), response(commands),
            ]),
            patch.object(
                cat_detector, "send_telegram_bot_message",
                side_effect=stop_after_replies,
            ) as reply,
        ):
            cat_detector.telegram_command_listener(args, stop, Mock(), Mock())

        self.assertEqual(reply.call_count, 3)
        self.assertEqual(
            [call.args[2] for call in reply.call_args_list],
            [cat_detector.TELEGRAM_COMMAND_HELP_MESSAGE] * 3,
        )

    def test_status_query_returns_multiline_status(self):
        args = SimpleNamespace(telegram_send=False)
        stop = threading.Event()

        def response(updates):
            return io.BytesIO(json.dumps({"ok": True, "result": updates}).encode())

        commands = [
            {"update_id": 1, "message": {"chat": {"id": 42}, "text": "Q"}},
            {"update_id": 2, "message": {"chat": {"id": 42}, "text": "/q"}},
        ]
        statuses = iter([
            "\u2022 Detection: OFF\n\u2022 Live Audio: ON\n\u2022 Telegram Alerts: ON\n\u2022 Camera: Primary",
            "\u2022 Detection: ON\n\u2022 Live Audio: OFF\n\u2022 Telegram Alerts: OFF\n\u2022 Camera: Reolink",
        ])

        def stop_after_replies(*args):
            if reply.call_count == 2:
                stop.set()

        with (
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector.urllib.request, "urlopen", side_effect=[
                response([]), response(commands),
            ]),
            patch.object(
                cat_detector, "send_telegram_bot_message",
                side_effect=stop_after_replies,
            ) as reply,
        ):
            cat_detector.telegram_command_listener(
                args, stop, Mock(), Mock(), Mock(),
                lambda: next(statuses),
            )

        self.assertEqual(
            [call.args[2] for call in reply.call_args_list],
            [
                "\u2022 Detection: OFF\n\u2022 Live Audio: ON\n\u2022 Telegram Alerts: ON\n\u2022 Camera: Primary",
                "\u2022 Detection: ON\n\u2022 Live Audio: OFF\n\u2022 Telegram Alerts: OFF\n\u2022 Camera: Reolink",
            ],
        )

    def test_command_poll_retries_and_reports_recovery(self):
        args = SimpleNamespace(telegram_send=False)
        stop = threading.Event()
        command = {"update_id": 1, "message": {"chat": {"id": 42}, "text": "p"}}

        def response(payload):
            return io.BytesIO(json.dumps(payload).encode())

        with (
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector.urllib.request, "urlopen", side_effect=[
                response({"ok": True, "result": []}),
                cat_detector.urllib.error.URLError(OSError(10054, "Connection reset")),
                cat_detector.urllib.error.URLError(OSError(10054, "Connection reset")),
                response({"ok": False, "description": "temporary error"}),
                response({"ok": True, "result": [command]}),
            ]) as urlopen,
            patch.object(stop, "wait", return_value=False) as wait,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            request_snapshot = Mock(side_effect=stop.set)
            cat_detector.telegram_command_listener(args, stop, Mock(), request_snapshot)

        self.assertEqual(urlopen.call_count, 5)
        self.assertEqual([call.args for call in wait.call_args_list], [(1,), (5,), (5,)])
        request_snapshot.assert_called_once()
        self.assertIn("poll failed:", output.getvalue())
        self.assertIn("poll rejected: temporary error", output.getvalue())
        self.assertEqual(output.getvalue().count("telegram_command_poll_recovered=True"), 1)

    def test_single_connection_reset_is_retried_quietly_with_short_poll(self):
        stop = threading.Event()
        command = {"update_id": 1, "message": {"chat": {"id": 42}, "text": "p"}}
        with (
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector.urllib.request, "urlopen", side_effect=[
                io.BytesIO(b'{"ok": true, "result": []}'),
                cat_detector.urllib.error.URLError(OSError(10054, "Connection reset")),
                io.BytesIO(json.dumps({"ok": True, "result": [command]}).encode()),
            ]) as urlopen,
            patch.object(stop, "wait", return_value=False),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cat_detector.telegram_command_listener(
                SimpleNamespace(telegram_send=False), stop, Mock(), Mock(side_effect=stop.set)
            )

        self.assertIn(b"timeout=0", urlopen.call_args_list[2].args[0].data)
        self.assertNotIn("poll failed", output.getvalue())
        self.assertNotIn("poll_recovered", output.getvalue())

    def test_requested_snapshot_is_sent_when_alerts_are_disabled(self):
        args = SimpleNamespace(telegram_send=False, telegram_config="alerts.conf")
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        with patch.object(cat_detector, "notify_telegram_snapshot") as notify:
            cat_detector.send_requested_telegram_snapshot(args, frame)
        snapshot_args, sent_frame, caption = notify.call_args.args
        self.assertTrue(snapshot_args.telegram_send)
        self.assertEqual(snapshot_args.telegram_config, "alerts.conf")
        self.assertIs(sent_frame, frame)
        self.assertIn("Requested stream snapshot", caption)
        self.assertFalse(args.telegram_send)

    def test_requested_snapshot_reports_missing_frame(self):
        args = SimpleNamespace(telegram_token="token", telegram_chat_id="42", telegram_send=False)
        with (
            patch.object(cat_detector, "send_telegram_bot_message") as reply,
            patch.object(cat_detector, "notify_telegram_snapshot") as notify,
        ):
            cat_detector.send_requested_telegram_snapshot(args, None)
        reply.assert_called_once_with("token", "42", "Snapshot unavailable: no camera frame is available.")
        notify.assert_not_called()

    def test_video_snapshot_command_uses_latest_capture(self):
        frame = np.ones((8, 8, 3), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 30
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        model = Mock()
        model.names = {0: "cat"}
        listener_ready = threading.Event()
        frame_ready = threading.Event()
        requested = threading.Event()

        def listen(args, stop, toggle, request_snapshot, toggle_detection, get_detector_status, *, toggle_audio):
            request_snapshot()
            listener_ready.set()
            if frame_ready.wait(2):
                request_snapshot()
            requested.set()

        def read_frame(*args):
            if not listener_ready.wait(2):
                raise RuntimeError("Telegram listener did not start")
            return True, frame, False

        def predict(**kwargs):
            frame_ready.set()
            if not requested.wait(2):
                raise RuntimeError("Telegram snapshot was not requested")
            return [result]

        model.predict.side_effect = predict
        args = cat_detector.build_parser().parse_args([
            "video", "--source", "test", "--max-frames", "1", "--snapshot-dir", "",
            "--no-play-audio", "--no-auto-record", "--no-beep-on-cat",
        ])
        with (
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
            patch.object(cat_detector, "read_capture_with_timeout", side_effect=read_frame),
            patch.multiple(
                cat_detector,
                resolve_telegram_credentials=Mock(return_value=("token", "42")),
                write_telegram_config=Mock(),
                telegram_command_listener=Mock(side_effect=listen),
            ),
            patch.object(cat_detector, "send_telegram_bot_message") as reply,
            patch.object(cat_detector, "notify_telegram_snapshot") as notify,
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cat_detector.detect_video(args)

        reply.assert_called_once_with("token", "42", "Snapshot unavailable: no camera frame is available.")
        notify.assert_called_once()
        snapshot_args, actual_frame, _ = notify.call_args.args
        self.assertTrue(snapshot_args.telegram_send)
        self.assertFalse(args.telegram_send)
        np.testing.assert_array_equal(actual_frame, frame)

    def test_window_d_keys_toggle_detection_and_keep_the_preview_running(self):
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
        detection_paused = threading.Event()

        def listen(
            args, stop, toggle_telegram, request_snapshot, toggle_detection,
            get_detector_status, *, toggle_audio,
        ):
            self.assertFalse(toggle_detection())
            detection_paused.set()

        def read_frame(*args):
            if not detection_paused.wait(2):
                raise RuntimeError("Telegram detection toggle was not processed")
            return True, frame.copy(), False

        args = cat_detector.build_parser().parse_args([
            "video", "--source", "test", "--max-frames", "3", "--display",
            "--no-fit-display", "--snapshot-dir", "", "--no-auto-record",
            "--no-play-audio", "--no-beep-on-cat",
        ])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
            patch.object(cat_detector, "read_capture_with_timeout", side_effect=read_frame),
            patch.multiple(
                cat_detector,
                resolve_telegram_credentials=Mock(return_value=("token", "42")),
                write_telegram_config=Mock(),
                telegram_command_listener=Mock(side_effect=listen),
            ),
            patch.object(cat_detector, "send_telegram_bot_message") as reply,
            patch.object(cat_detector.cv2, "namedWindow"),
            patch.object(cat_detector.cv2, "imshow") as imshow,
            patch.object(
                cat_detector.cv2, "waitKey",
                side_effect=[0, 0, ord("D"), ord("d"), 0],
            ),
            patch.object(cat_detector.cv2, "getWindowProperty", return_value=1),
            patch.object(cat_detector.cv2, "destroyAllWindows"),
            patch.object(cat_detector, "_apply_cv2_window_icon"),
            patch.object(cat_detector, "draw_status_banner", wraps=cat_detector.draw_status_banner) as status,
            patch.object(cat_detector, "filter_person_detections"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch.object(cat_detector.os, "getcwd", return_value=directory),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cat_detector.detect_video(args)

        model.predict.assert_called_once()
        self.assertEqual(imshow.call_count, 4)
        self.assertEqual(
            sum(call.args[1] == "DETECTION PAUSED" for call in status.call_args_list),
            2,
        )
        self.assertEqual([call.args[2] for call in reply.call_args_list], [
            "Video window: Detection is on.",
            "Video window: Detection is off.",
        ])

    def test_disabling_detection_waits_for_in_flight_inference(self):
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 30
        model = Mock()
        model.names = {0: "cat"}
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        inference_started = threading.Event()
        toggle_requested = threading.Event()
        inference_returned = threading.Event()
        toggle_results = []
        toggle_completed_after_inference = []

        def listen(args, stop, toggle_telegram, request_snapshot, toggle_detection, get_detector_status, *, toggle_audio):
            if not inference_started.wait(2):
                raise RuntimeError("Inference did not start")
            toggle_requested.set()
            toggle_results.append(toggle_detection())
            toggle_completed_after_inference.append(inference_returned.is_set())
            stop.set()

        def predict(**kwargs):
            inference_started.set()
            if not toggle_requested.wait(2):
                raise RuntimeError("Detection toggle was not requested")
            inference_returned.set()
            return [result]

        model.predict.side_effect = predict
        args = cat_detector.build_parser().parse_args([
            "video", "--source", "test", "--max-frames", "1", "--snapshot-dir", "",
            "--no-play-audio", "--no-auto-record", "--no-beep-on-cat",
        ])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
            patch.object(cat_detector, "read_capture_with_timeout", return_value=(True, frame, False)),
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("token", "42")),
            patch.object(cat_detector, "write_telegram_config"),
            patch.object(cat_detector, "telegram_command_listener", side_effect=listen),
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector, "filter_person_detections"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch.object(cat_detector.os, "getcwd", return_value=directory),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cat_detector.detect_video(args)

        self.assertEqual(toggle_results, [False])
        self.assertEqual(toggle_completed_after_inference, [True])

    def test_hourly_keepalive_is_default_on_and_configurable(self):
        with patch.dict(os.environ):
            os.environ.pop("CAT_DETECTOR_TELEGRAM_KEEPALIVE", None)
            default_args = cat_detector.build_parser().parse_args(["video", "--source", "camera"])
            disabled_args = cat_detector.build_parser().parse_args([
                "video", "--source", "camera", "--no-telegram-keepalive",
            ])
        with patch.dict(os.environ, {"CAT_DETECTOR_TELEGRAM_KEEPALIVE": "false"}):
            env_disabled_args = cat_detector.build_parser().parse_args([
                "video", "--source", "camera",
            ])
        self.assertTrue(default_args.telegram_keepalive)
        self.assertFalse(disabled_args.telegram_keepalive)
        self.assertFalse(env_disabled_args.telegram_keepalive)

    def test_hourly_keepalive_runs_at_next_clock_hour(self):
        now = datetime(2026, 12, 4, 11, 0, 0)
        next_send_at = datetime(2026, 12, 4, 11, 0, 0)
        frame = object()
        args = SimpleNamespace(telegram_send=True, telegram_keepalive=True)
        with (
            patch.object(cat_detector, "datetime", SimpleNamespace(now=lambda: now)),
            patch.object(cat_detector, "notify_telegram_snapshot") as notify,
        ):
            updated_time = cat_detector.maybe_send_hourly_keepalive(
                args, frame, next_send_at, detection_enabled=False,
            )
        self.assertEqual(updated_time, datetime(2026, 12, 4, 12, 0, 0))
        notify.assert_called_once_with(
            args, frame,
            "Hourly stream keepalive at 2026-12-04 11:00:00.\n"
            "Detection is off; Telegram alerts are on.",
        )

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
        self.assertEqual(run.call_args.kwargs["timeout"], 60)
        self.assertIn("telegram_send_warning=telegram.error.NetworkError: httpx.ConnectError:", output.getvalue())
        self.assertIn("telegram_send_retry_succeeded=True; snapshot=snapshot.jpg", output.getvalue())
        self.assertNotIn("Traceback", output.getvalue())
        self.assertNotIn("telegram_send_error=", output.getvalue())

    def test_text_alert_reports_success_after_connection_retry(self):
        error = subprocess.CalledProcessError(
            1, "telegram-send", stderr="telegram.error.NetworkError: httpx.ConnectError:"
        )
        with (
            patch.object(cat_detector.subprocess, "run", side_effect=[error, Mock()]) as run,
            patch.object(cat_detector.time, "sleep"),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cat_detector.send_telegram_message(self.args, "Stream reconnected.")
        self.assertEqual(run.call_count, 2)
        self.assertIn("telegram_send_retry_succeeded=True", output.getvalue())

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
        self.assertIn("live_audio_interrupted=There is no driver", output.getvalue())
        process.wait.assert_called_once()

    def test_audio_device_loss_warns_only_if_restart_also_fails(self):
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 30
        model = Mock()
        model.names = {0: "cat"}
        model.predict.return_value = [Mock(boxes=None, plot=Mock(return_value=frame.copy()))]

        def player(failed):
            fake = Mock(spec=cat_detector.FFmpegPipeAudioPlayer)
            fake.output_failed = failed
            fake.output_open = not failed
            fake.output_error = "no driver"
            fake.poll.return_value = 1 if failed else None
            return fake

        for failures, warnings in ((1, 0), (3, 1)):
            players = [player(True) for _ in range(failures)] + [player(False)]
            args = cat_detector.build_parser().parse_args([
                "video", "--source", "test", "--max-frames", "6", "--snapshot-dir", "",
                "--no-auto-record", "--no-beep-on-cat",
            ])
            args.telegram_token = args.telegram_chat_id = ""
            clock = itertools.count(100, 31)
            with (
                self.subTest(failures=failures),
                patch.multiple(
                    cat_detector,
                    YOLO=Mock(return_value=model),
                    resolve_telegram_credentials=Mock(return_value=("", "")),
                    read_capture_with_timeout=Mock(return_value=(True, frame, False)),
                    start_live_audio_playback=Mock(side_effect=players),
                    stop_live_audio_playback=Mock(),
                    print_inference_runtime_info=Mock(),
                    frame_has_cat=Mock(return_value=(False, 0.0)),
                    frame_has_any_class=Mock(return_value=False),
                    extract_plot_detections=Mock(return_value=[]),
                ),
                patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
                patch.object(cat_detector.time, "monotonic", side_effect=lambda: next(clock)),
                patch("builtins.input", side_effect=EOFError),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                cat_detector.detect_video(args)
                self.assertEqual(output.getvalue().count("live_audio_warning="), warnings)
                self.assertEqual(output.getvalue().count("live_audio_started=True"), 1)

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
        args.telegram_token = args.telegram_chat_id = ""
        clock = itertools.count(100, 31)
        with (
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("", "")),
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
