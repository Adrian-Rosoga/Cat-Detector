import contextlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np
from ultralytics.engine.results import Results

import cat_detector


class AutoRecordingTests(unittest.TestCase):
    def test_options_defaults_overrides_and_invalid_intervals(self):
        with patch.dict(os.environ, {}, clear=True):
            parser = cat_detector.build_parser()
            args = parser.parse_args(["video"])
            self.assertTrue(args.auto_record)
            self.assertEqual(args.auto_record_seconds, 5)
            self.assertEqual(args.auto_record_pre_roll_seconds, 5)
            args = parser.parse_args([
                "video", "--no-auto-record", "--auto-record-seconds", "2.5",
                "--auto-record-pre-roll-seconds", "1.5",
            ])
            self.assertFalse(args.auto_record)
            self.assertEqual(args.auto_record_seconds, 2.5)
            self.assertEqual(args.auto_record_pre_roll_seconds, 1.5)
            for value in ("-1", "nan", "inf", "invalid"):
                with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        parser.parse_args(["video", "--auto-record-seconds", value])
                    with self.assertRaises(SystemExit):
                        parser.parse_args(["video", "--auto-record-pre-roll-seconds", value])
        with patch.dict(os.environ, {
            "CAT_DETECTOR_AUTO_RECORD": "false",
            "CAT_DETECTOR_AUTO_RECORD_SECONDS": "3",
            "CAT_DETECTOR_AUTO_RECORD_PRE_ROLL_SECONDS": "4",
        }):
            args = cat_detector.build_parser().parse_args(["video", "--auto-record"])
            self.assertTrue(args.auto_record)
            self.assertEqual(args.auto_record_seconds, 3)
            self.assertEqual(args.auto_record_pre_roll_seconds, 4)

    def test_pre_roll_keeps_recent_frames_and_writes_them_before_detection(self):
        recording = Mock()
        recording.writer = None

        def start(frame):
            recording.writer = object()

        recording.start.side_effect = start
        automatic = cat_detector.AutomaticRecording(recording, 60, pre_roll_seconds=1)
        try:
            with patch.object(cat_detector.time, "monotonic", side_effect=[0, 1.5, 2, 2]):
                automatic.write("expired")
                automatic.write("recent")
                recording.write.assert_not_called()
                automatic.detection("detection")
            self.assertEqual(
                [call.args[0] for call in recording.write.call_args_list],
                ["recent", "detection"],
            )
        finally:
            automatic.close()

    def test_timer_extends_on_detection_and_stops_without_more_frames(self):
        recording = Mock()
        recording.writer = None
        stopped = threading.Event()

        def start(frame):
            recording.writer = object()

        def stop():
            recording.writer = None
            stopped.set()

        recording.start.side_effect = start
        recording.stop.side_effect = stop
        automatic = cat_detector.AutomaticRecording(recording, 0.3)
        try:
            automatic.detection("first")
            time.sleep(0.2)
            automatic.detection("second")
            self.assertFalse(stopped.wait(0.18))
            self.assertTrue(stopped.wait(1))
            self.assertEqual(recording.start.call_count, 1)
            self.assertEqual(recording.write.call_count, 2)
        finally:
            automatic.close()

    def test_default_tail_expires_five_seconds_after_last_detection(self):
        recording = Mock()
        recording.writer = None
        recording.start.side_effect = lambda frame: setattr(recording, "writer", object())
        with patch.dict(os.environ, {}, clear=True):
            seconds = cat_detector.build_parser().parse_args(["video"]).auto_record_seconds
        automatic = cat_detector.AutomaticRecording(recording, seconds)
        try:
            with (
                patch.object(cat_detector.time, "monotonic", side_effect=[100, 100, 104, 105, 109]),
                patch.object(cat_detector.threading, "Timer") as timer,
            ):
                automatic.detection("first")
                self.assertEqual(timer.call_args.args[0], 5)
                automatic.detection("second")
                automatic._expire()
                self.assertEqual(timer.call_args.args[0], 4)
                recording.stop.assert_not_called()
                automatic._expire()
                recording.stop.assert_called_once()
        finally:
            automatic.close()

    def test_finalizing_audio_does_not_block_new_detection_and_shutdown_waits(self):
        old = Mock()
        old.writer = object()
        replacement = Mock()
        replacement.writer = None
        old.fresh.return_value = replacement
        finalizing = threading.Event()
        release = threading.Event()
        detected = threading.Event()
        closed = threading.Event()

        def finish_old():
            finalizing.set()
            release.wait(5)

        def start_new(frame):
            replacement.writer = object()

        old.stop.side_effect = finish_old
        replacement.start.side_effect = start_new
        automatic = cat_detector.AutomaticRecording(old, 10)
        automatic.deadline = 0
        timer = threading.Thread(target=automatic._expire)
        timer.start()
        detection = threading.Thread(target=lambda: (automatic.detection("frame"), detected.set()))
        shutdown = threading.Thread(target=lambda: (automatic.close(), closed.set()))
        try:
            self.assertTrue(finalizing.wait(2))
            detection.start()
            self.assertTrue(detected.wait(1), "detection blocked on audio finalization")
            replacement.start.assert_called_once_with("frame")
            replacement.write.assert_called_once_with("frame")
            shutdown.start()
            self.assertFalse(closed.wait(0.1), "shutdown did not wait for finalization")
        finally:
            release.set()
            timer.join(5)
            if detection.ident is not None:
                detection.join(5)
            if shutdown.ident is not None:
                shutdown.join(5)
            else:
                automatic.close()
        self.assertTrue(closed.is_set())

    def run_video(self, directory, display=False, enabled=True, inference_failure=False, snapshots=""):
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        names = {0: "cat"}
        results = [
            Results(frame, path="test", names=names, boxes=np.array([[1, 1, 10, 10, 0.9, 0]], dtype=np.float32)),
            Results(frame, path="test", names=names, boxes=np.empty((0, 6), dtype=np.float32)),
        ]
        model = Mock()
        model.names = names
        model.predict.side_effect = (
            [[results[0]], RuntimeError("inference failed"), [results[1]]]
            if inference_failure else [[result] for result in results]
        )
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 30
        capture.read.return_value = (True, frame.copy())
        writers = []
        paths = []

        def create_writer(path, *args, **kwargs):
            writer = Mock()
            paths.append(path)
            writers.append(writer)
            return writer, "mp4v", "test"

        options = [
            "video", "--source", "test", "--max-frames", "4", "--frame-skip", "1",
            "--snapshot-dir", snapshots, "--snapshot-cooldown", "0",
            "--no-play-audio", "--no-record-audio", "--no-beep-on-cat",
        ]
        if display:
            options.extend(["--display", "--no-fit-display"])
        if not enabled:
            options.append("--no-auto-record")
        args = cat_detector.build_parser().parse_args(options)
        with (
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
            patch.object(cat_detector, "create_video_writer_with_fallback", side_effect=create_writer),
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector.os, "getcwd", return_value=directory),
            patch.object(cat_detector.cv2, "namedWindow"),
            patch.object(cat_detector.cv2, "imshow"),
            patch.object(cat_detector.cv2, "waitKey", side_effect=[0, 0, ord("r"), ord("r"), 0, 0]),
            patch.object(cat_detector.cv2, "getWindowProperty", return_value=1),
            patch.object(cat_detector.cv2, "destroyAllWindows"),
            patch.object(cat_detector, "_apply_cv2_window_icon"),
            patch.object(cat_detector.cv2, "setWindowProperty"),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cat_detector.detect_video(args)
        return paths, writers

    def test_headless_records_detection_and_skipped_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            paths, writers = self.run_video(directory)
            self.assertEqual(len(paths), 1)
            self.assertRegex(Path(paths[0]).name, r"^recording_\d{8}_\d{6}_auto\.mp4$")
            self.assertEqual(writers[0].write.call_count, 4)
            writers[0].release.assert_called_once()

    def test_disabled_does_not_record(self):
        with tempfile.TemporaryDirectory() as directory:
            paths, _ = self.run_video(directory, enabled=False)
            self.assertEqual(paths, [])

    def test_inference_failure_does_not_drop_the_recorded_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            paths, writers = self.run_video(directory, inference_failure=True)
            self.assertEqual(len(paths), 1)
            self.assertEqual(writers[0].write.call_count, 5)

    def test_manual_and_automatic_recordings_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            paths, writers = self.run_video(directory, display=True)
            self.assertEqual(len(paths), 2)
            self.assertRegex(Path(paths[0]).name, r"^recording_\d{8}_\d{6}\.mp4$")
            self.assertRegex(Path(paths[1]).name, r"^recording_\d{8}_\d{6}_auto\.mp4$")
            self.assertEqual(writers[0].write.call_count, 1)
            self.assertEqual(writers[1].write.call_count, 4)
            for writer in writers:
                writer.release.assert_called_once()

    def test_multiple_snapshots_in_one_second_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(cat_detector.time, "strftime", return_value="20261201_052843"),
                patch.object(cat_detector, "frame_has_any_class", return_value=True),
            ):
                self.run_video(directory, enabled=False, snapshots=directory)
            names = sorted(path.name for path in Path(directory).glob("*.jpg"))
            self.assertEqual(names, ["snapshot_20261201_052843-2.jpg", "snapshot_20261201_052843.jpg"])
            for name in names:
                self.assertIsNotNone(cat_detector.cv2.imread(str(Path(directory) / name)))

    def test_same_second_recordings_preserve_video_and_orphan_audio(self):
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            recordings = Path(directory) / "recordings"
            recordings.mkdir()
            (recordings / "recording_20261201_052843_auto.wav").write_bytes(b"audio")
            with (
                patch.object(cat_detector.os, "getcwd", return_value=directory),
                patch.object(cat_detector.time, "strftime", return_value="20261201_052843"),
                patch.object(cat_detector, "create_video_writer_with_fallback", side_effect=[
                    (Mock(), "mp4v", "test"), (Mock(), "mp4v", "test"),
                ]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                recording = cat_detector.Recording("test", 10, None, False, 0, lambda: None, automatic=True)
                recording.start(frame)
                recording.stop()
                recording.start(frame)
                recording.stop()
            self.assertEqual(
                sorted(path.name for path in recordings.iterdir()),
                ["recording_20261201_052843-2_auto.mp4", "recording_20261201_052843-3_auto.mp4",
                 "recording_20261201_052843_auto.wav"],
            )
            self.assertEqual((recordings / "recording_20261201_052843_auto.wav").read_bytes(), b"audio")

    def test_creates_readable_mp4(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(cat_detector.os, "getcwd", return_value=directory):
                recording = cat_detector.Recording("test", 10, None, False, 0, lambda: None, automatic=True)
                automatic = cat_detector.AutomaticRecording(recording, 1)
                try:
                    automatic.write(frame)
                    automatic.write(frame)
                    automatic.detection(frame)
                    for _ in range(4):
                        automatic.write(frame)
                    timeout = time.monotonic() + 5
                    while automatic.is_recording() and time.monotonic() < timeout:
                        time.sleep(0.02)
                    self.assertFalse(automatic.is_recording())
                finally:
                    automatic.close()
            files = list((Path(directory) / "recordings").glob("*_auto.mp4"))
            self.assertEqual(len(files), 1)
            capture = cat_detector.cv2.VideoCapture(str(files[0]))
            try:
                self.assertTrue(capture.isOpened())
                self.assertEqual(int(capture.get(cat_detector.cv2.CAP_PROP_FRAME_COUNT)), 7)
                self.assertTrue(capture.read()[0])
            finally:
                capture.release()

    def test_automatic_finalization_keeps_video_and_audio(self):
        ffmpeg = cat_detector.resolve_ffmpeg_executable()
        if not ffmpeg:
            self.skipTest("ffmpeg is unavailable")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        process = Mock()
        process.poll.return_value = 0

        def start_audio(source, path, executable):
            with wave.open(path, "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(44100)
                audio.writeframes(b"\0\0" * 44100)
            return process

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(cat_detector.os, "getcwd", return_value=directory),
            patch.object(cat_detector, "start_source_audio_capture", side_effect=start_audio),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            recording = cat_detector.Recording("test", 10, ffmpeg, True, 0, lambda: None, automatic=True)
            automatic = cat_detector.AutomaticRecording(recording, 0.3)
            try:
                automatic.detection(frame)
                for _ in range(9):
                    automatic.write(frame)
                timeout = time.monotonic() + 5
                while automatic.is_recording() and time.monotonic() < timeout:
                    time.sleep(0.02)
                self.assertFalse(automatic.is_recording())
            finally:
                automatic.close()
            files = list((Path(directory) / "recordings").glob("*_auto.mp4"))
            self.assertEqual(len(files), 1)
            capture = cat_detector.cv2.VideoCapture(str(files[0]))
            try:
                self.assertTrue(capture.isOpened())
                self.assertTrue(capture.read()[0])
            finally:
                capture.release()
            result = subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(files[0]), "-vn", "-f", "s16le", "-"],
                capture_output=True, check=True,
            )
            self.assertGreater(len(result.stdout), 0)
            self.assertEqual(list((Path(directory) / "recordings").glob("*.wav")), [])

    def test_manual_and_auto_audio_capture_do_not_share_the_live_tap(self):
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        tap = Mock(spec=cat_detector.FFmpegPipeAudioPlayer)
        tap.poll.return_value = None
        process = Mock()
        process.poll.return_value = 0
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(cat_detector.os, "getcwd", return_value=directory),
            patch.object(cat_detector, "create_video_writer_with_fallback", side_effect=[
                (Mock(), "mp4v", "test"), (Mock(), "mp4v", "test"),
            ]),
            patch.object(cat_detector, "start_source_audio_capture", return_value=process) as start_audio,
            patch.object(cat_detector, "stop_source_audio_capture") as stop_audio,
            patch.object(cat_detector.os.path, "isfile", return_value=True),
            patch.object(cat_detector, "mux_video_with_audio", return_value=True) as mux,
            patch.object(cat_detector.os, "replace"),
            patch.object(cat_detector.os, "remove"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            manual = cat_detector.Recording("source", 10, "ffmpeg", True, 24, lambda: tap)
            auto = cat_detector.Recording("source", 10, "ffmpeg", True, 24, lambda: tap, automatic=True)
            manual.start(frame)
            auto.start(frame)
            self.assertTrue(start_audio.call_args.args[1].endswith("_auto.wav"))
            tap.start_recording.assert_called_once()
            auto.stop()
            tap.stop_recording.assert_not_called()
            manual.stop()
            tap.stop_recording.assert_called_once()
            stop_audio.assert_called_once_with(process)
            self.assertEqual(mux.call_count, 2)


if __name__ == "__main__":
    unittest.main()
