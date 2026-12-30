import unittest
from unittest.mock import patch

import numpy as np

import cat_detector
from cat_detector import fit_frame_to_screen, fitted_size


class DisplayFitTests(unittest.TestCase):
    def test_controls_watermark_shows_audio_state(self):
        frame = np.zeros((80, 1510, 3), dtype=np.uint8)
        for enabled, state in ((True, "ON"), (False, "OFF")):
            with self.subTest(enabled=enabled), patch.object(cat_detector.cv2, "putText") as put_text:
                cat_detector.draw_watermark_q(frame, live_audio_enabled=enabled)
                self.assertEqual(
                    put_text.call_args_list[0].args[1],
                    "Controls: Quit | Options | Recording is OFF | Snapshot | "
                    f"Audio is {state} | Telegram is ON | Detection is ON",
                )

    def test_controls_watermark_underlines_each_command_letter(self):
        frame = np.zeros((80, 1510, 3), dtype=np.uint8)
        with patch.object(cat_detector.cv2, "line") as line:
            cat_detector.draw_watermark_q(frame, live_audio_enabled=False, camera_name="Primary")
        starts = [call.args[1][0] for call in line.call_args_list]
        self.assertEqual(len(starts), 8)
        self.assertEqual(starts, sorted(set(starts)))
        colors = [call.args[3] for call in line.call_args_list]
        self.assertEqual(colors[4], (0, 255, 255))
        self.assertEqual(colors.count((0, 0, 200)), 7)

    def test_controls_watermark_shows_detection_state(self):
        frame = np.zeros((80, 1510, 3), dtype=np.uint8)
        for enabled, expected in ((True, "Detection is ON"), (False, "Detection is OFF")):
            with self.subTest(enabled=enabled), patch.object(cat_detector.cv2, "putText") as put_text:
                cat_detector.draw_watermark_q(
                    frame, live_audio_enabled=True, detection_enabled=enabled,
                )
                text = put_text.call_args_list[0].args[1]
                font_scale = put_text.call_args_list[0].args[4]
                text_width = cat_detector.cv2.getTextSize(
                    text, cat_detector.cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2,
                )[0][0]
                self.assertIn(expected, text)
                self.assertLessEqual(text_width + 40, frame.shape[1])

    def test_only_controls_changed_from_defaults_are_highlighted(self):
        frame = np.zeros((80, 1510, 3), dtype=np.uint8)
        cases = [
            ({}, []),
            ({"recording_enabled": True}, ["Recording is ON"]),
            ({"live_audio_enabled": False}, ["Audio is OFF"]),
            ({"telegram_enabled": False}, ["Telegram is OFF"]),
            ({"detection_enabled": False}, ["Detection is OFF"]),
            ({"camera_name": "Reolink"}, ["Camera: Reolink"]),
            ({
                "live_audio_enabled": False, "telegram_enabled": False,
                "detection_enabled": False, "camera_name": "Reolink",
            }, ["Audio is OFF", "Telegram is OFF", "Detection is OFF", "Camera: Reolink"]),
        ]
        for changes, expected in cases:
            with self.subTest(changes=changes), patch.object(cat_detector.cv2, "putText") as put_text:
                options = {"live_audio_enabled": True, "telegram_enabled": True, "camera_name": "Primary"}
                options.update(changes)
                cat_detector.draw_watermark_q(frame, **options)
                highlights = put_text.call_args_list[1:]
                self.assertEqual([call.args[1] for call in highlights], expected)
                self.assertTrue(all(call.args[5] == (0, 255, 255) for call in highlights))
                self.assertEqual(put_text.call_args_list[0].args[5], (0, 0, 200))

    def test_audio_and_telegram_use_configured_startup_defaults(self):
        frame = np.zeros((80, 1510, 3), dtype=np.uint8)
        for enabled, expected in (
            (False, []),
            (True, ["Audio is ON", "Telegram is ON"]),
        ):
            with self.subTest(enabled=enabled), patch.object(cat_detector.cv2, "putText") as put_text:
                cat_detector.draw_watermark_q(
                    frame, enabled, enabled,
                    default_live_audio_enabled=False, default_telegram_enabled=False,
                )
                self.assertEqual([call.args[1] for call in put_text.call_args_list[1:]], expected)

    def test_highlighted_text_is_yellow_on_dark_background(self):
        frame = np.zeros((80, 1510, 3), dtype=np.uint8)
        cat_detector.draw_watermark_q(frame, live_audio_enabled=False)
        self.assertTrue(np.any(np.all(frame == (0, 255, 255), axis=2)))
        self.assertTrue(np.any(np.all(frame == (25, 25, 25), axis=2)))

    def test_larger_version_banner_stays_clear_of_controls(self):
        frame = np.zeros((80, 1510, 3), dtype=np.uint8)
        with patch.object(cat_detector.cv2, "putText") as put_text:
            cat_detector.draw_watermark_q(frame, live_audio_enabled=True)
            cat_detector.draw_version_banner(frame)

        controls_call, version_call = put_text.call_args_list
        controls_scale = controls_call.args[4]
        controls_width = cat_detector.cv2.getTextSize(
            controls_call.args[1], controls_call.args[3], controls_scale, 2,
        )[0][0]
        controls_right = 14 + controls_width
        version_scale = version_call.args[4]
        version_left = version_call.args[2][0]

        self.assertGreater(version_scale, controls_scale)
        self.assertLessEqual(controls_right + 12, version_left)

    def test_window_size_fills_available_height(self):
        self.assertEqual(fitted_size(2304, 1296, 3424, 1353), (2405, 1353))

    def test_window_size_fits_available_width(self):
        self.assertEqual(fitted_size(2304, 1296, 1000, 850), (1000, 562))

    def test_wide_window_fills_height_with_side_bars(self):
        frame = np.full((90, 160, 3), 255, dtype=np.uint8)
        fitted = fit_frame_to_screen(frame, 400, 180)

        self.assertEqual(fitted.shape, (180, 400, 3))
        self.assertTrue(np.all(fitted[:, :40] == 0))
        self.assertTrue(np.all(fitted[:, 40:360] == 255))
        self.assertTrue(np.all(fitted[:, 360:] == 0))

    def test_narrow_window_fits_width_with_top_and_bottom_bars(self):
        frame = np.full((90, 160, 3), 255, dtype=np.uint8)
        fitted = fit_frame_to_screen(frame, 160, 120)

        self.assertEqual(fitted.shape, (120, 160, 3))
        self.assertTrue(np.all(fitted[:15] == 0))
        self.assertTrue(np.all(fitted[15:105] == 255))
        self.assertTrue(np.all(fitted[105:] == 0))

    def test_larger_frame_scales_down_to_fit(self):
        frame = np.full((360, 640, 3), 255, dtype=np.uint8)
        fitted = fit_frame_to_screen(frame, 400, 180)

        self.assertEqual(fitted.shape, (180, 400, 3))
        self.assertTrue(np.all(fitted[:, :40] == 0))
        self.assertTrue(np.all(fitted[:, 40:360] == 255))
        self.assertTrue(np.all(fitted[:, 360:] == 0))


if __name__ == "__main__":
    unittest.main()
