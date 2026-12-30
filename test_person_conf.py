import contextlib
import io
import os
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from ultralytics.engine.results import Results

import cat_detector


NAMES = {0: "person", 15: "cat"}


def make_result(detections, use_torch=False):
    boxes = np.array(detections, dtype=np.float32).reshape(-1, 6)
    if use_torch:
        boxes = torch.from_numpy(boxes)
    return Results(np.zeros((40, 40, 3), dtype=np.uint8), path="test", names=NAMES, boxes=boxes)


class PersonConfidenceTests(unittest.TestCase):
    def test_giraffe_is_excluded_from_trigger_classes(self):
        names = ["cat", "giraffe", "zebra"]
        for model_names in (names, dict(enumerate(names))):
            with self.subTest(model_names=model_names):
                self.assertEqual(cat_detector.get_snapshot_trigger_class_ids(model_names), {0, 2})

    def test_animal_alert_options_default_enabled_and_disable_individually(self):
        names = ["cat", "horse", "cow", "elephant", "sheep"]
        parser = cat_detector.build_parser()
        for animal in ("horse", "cow", "elephant"):
            with self.subTest(animal=animal):
                args = parser.parse_args(["video", f"--no-alert-{animal}"])
                enabled = {
                    name: getattr(args, f"alert_{name}")
                    for name in ("horse", "cow", "elephant")
                }
                class_ids = cat_detector.get_snapshot_trigger_class_ids(
                    names,
                    include_horse=enabled["horse"],
                    include_cow=enabled["cow"],
                    include_elephant=enabled["elephant"],
                )
                self.assertEqual(class_ids, set(range(len(names))) - {names.index(animal)})
        self.assertEqual(cat_detector.get_snapshot_trigger_class_ids(names), set(range(len(names))))

    def test_video_applies_animal_alert_options_to_inference(self):
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 30
        model = Mock()
        model.names = {0: "cat", 1: "horse", 2: "cow", 3: "elephant", 4: "sheep", 5: "giraffe"}
        result = Mock()
        result.boxes = None
        result.plot.return_value = frame.copy()
        model.predict.return_value = [result]
        args = cat_detector.build_parser().parse_args([
            "video", "--source", "test", "--max-frames", "1", "--snapshot-dir", "",
            "--no-play-audio", "--no-auto-record", "--no-beep-on-cat",
            "--no-alert-horse", "--no-alert-cow", "--no-alert-elephant",
        ])
        with (
            patch.object(cat_detector, "YOLO", return_value=model),
            patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
            patch.object(cat_detector, "read_capture_with_timeout", return_value=(True, frame, False)),
            patch.object(cat_detector, "resolve_telegram_credentials", return_value=("", "")),
            patch.object(cat_detector, "print_inference_runtime_info"),
            patch.object(cat_detector, "frame_has_cat", return_value=(False, 0.0)),
            patch.object(cat_detector, "frame_has_any_class", return_value=False),
            patch.object(cat_detector, "extract_plot_detections", return_value=[]),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cat_detector.detect_video(args)
        self.assertEqual(model.predict.call_args.kwargs["classes"], [0, 4])

    def test_filter_keeps_cat_and_person_at_threshold(self):
        detections = [
            [1, 1, 10, 10, 0.32, 0],
            [1, 1, 10, 10, 0.50, 0],
            [1, 1, 10, 10, 0.31, 15],
        ]
        for use_torch in (False, True):
            with self.subTest(use_torch=use_torch):
                result = make_result(detections, use_torch)
                cat_detector.filter_person_detections(result, {0}, 0.5)
                self.assertEqual(result.boxes.cls.tolist(), [0, 15])
                self.assertEqual(cat_detector.frame_has_cat(result, {15})[0], True)
                self.assertEqual(result.plot().shape, (40, 40, 3))

    def test_default_and_person_class_lookup(self):
        parser = cat_detector.build_parser()
        self.assertIsNone(parser.parse_args(["video"]).person_conf)
        self.assertEqual(cat_detector.get_class_ids_by_name(["cat", "Person", "person"], "person"), {1, 2})
        result = make_result([[1, 1, 10, 10, 0.32, 0]])
        cat_detector.filter_person_detections(result, {0}, None)
        self.assertEqual(result.boxes.cls.tolist(), [0])

    def test_invalid_person_thresholds_are_rejected(self):
        parser = cat_detector.build_parser()
        for value in ("-0.1", "1.1", "nan", "inf", "invalid"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(["video", "--person-conf", value])

    def test_video_filters_before_snapshot_and_telegram(self):
        results = [
            make_result([[1, 1, 10, 10, 0.32, 0]]),
            make_result([[1, 1, 10, 10, 0.32, 0], [10, 10, 20, 20, 0.31, 15]]),
            make_result([[1, 1, 10, 10, 0.50, 0]]),
        ]
        model = Mock(names=NAMES)
        model.names = NAMES
        model.predict.side_effect = [[result] for result in results]
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 14
        capture.read.side_effect = [(True, np.zeros((40, 40, 3), dtype=np.uint8)) for _ in results]

        with tempfile.TemporaryDirectory() as snapshots:
            args = cat_detector.build_parser().parse_args([
                "--conf", "0.30", "video", "--source", "test",
                "--person-conf", "0.50", "--max-frames", "3",
                "--snapshot-dir", snapshots, "--snapshot-cooldown", "0",
                "--telegram-send", "--no-play-audio", "--no-keep-awake",
                "--no-beep-on-cat",
            ])
            with (
                patch.object(cat_detector, "YOLO", return_value=model),
                patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
                patch.object(cat_detector, "print_inference_runtime_info"),
                patch.object(cat_detector, "send_snapshot_via_telegram") as send,
                patch("builtins.input", side_effect=EOFError),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                cat_detector.detect_video(args)

            self.assertEqual([result.boxes.cls.tolist() for result in results], [[], [15], [0]])
            self.assertEqual(send.call_count, 2)
            self.assertEqual([call.args[3] for call in send.call_args_list], [["cat"], ["person"]])

    def test_video_sound_alert_is_cat_only_on_either_camera(self):
        cases = [
            ("primary", 0, 0.8, [], False),
            ("reolink", 0, 0.8, [], False),
            ("reolink", 0, 0.4, [], False),
            ("reolink", 0, 0.8, ["--no-beep-on-cat"], False),
            ("reolink", 0, 0.8, ["--no-alert-person"], False),
            ("primary", 15, 0.8, [], True),
            ("reolink", 15, 0.8, ["--no-alert-person"], True),
            ("reolink", 15, 0.8, ["--no-beep-on-cat"], False),
        ]
        for camera, class_id, confidence, flags, expected in cases:
            with self.subTest(camera=camera, class_id=class_id, confidence=confidence, flags=flags):
                frame = np.zeros((40, 40, 3), dtype=np.uint8)
                result = make_result([[1, 1, 10, 10, confidence, class_id]])
                model = Mock()
                model.names = NAMES
                model.predict.return_value = [result]
                capture = Mock()
                capture.isOpened.return_value = True
                capture.get.return_value = 30
                played = threading.Event()
                args = cat_detector.build_parser().parse_args([
                    "video", "--source", "test", "--alternate-source", "other",
                    "--person-conf", "0.5", "--beep-cooldown", "0", "--max-frames", "1",
                    "--snapshot-dir", "", "--no-play-audio", "--no-auto-record",
                    *flags,
                ])
                args.telegram_token = args.telegram_chat_id = ""
                with tempfile.TemporaryDirectory() as directory:
                    state_path = os.path.join(directory, "camera.json")
                    if camera == "reolink":
                        cat_detector.CameraSelection(state_path).request_switch()
                    with (
                        patch.object(cat_detector, "camera_state_path", return_value=state_path),
                        patch.object(cat_detector, "YOLO", return_value=model),
                        patch.object(cat_detector.cv2, "VideoCapture", return_value=capture),
                        patch.object(cat_detector, "read_capture_with_timeout", return_value=(True, frame, False)),
                        patch.object(cat_detector, "resolve_telegram_credentials", return_value=("", "")),
                        patch.object(cat_detector, "play_alert", side_effect=lambda *args: played.set()) as play,
                        patch.object(cat_detector, "print_inference_runtime_info"),
                        patch("builtins.input", side_effect=EOFError),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        cat_detector.detect_video(args)
                        self.assertEqual(played.wait(1 if expected else 0.1), expected)
                        if expected:
                            play.assert_called_once_with("coco", args.coco_sound_file)
                        else:
                            play.assert_not_called()


if __name__ == "__main__":
    unittest.main()
