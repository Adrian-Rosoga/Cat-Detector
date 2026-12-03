import unittest

import numpy as np

from cat_detector import fit_frame_to_screen, fitted_size


class DisplayFitTests(unittest.TestCase):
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
