import contextlib
import io
import tempfile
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


if __name__ == "__main__":
    unittest.main()
