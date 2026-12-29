import unittest
import numpy as np
from app import detect_and_circle_filters


class ColorCoverageTests(unittest.TestCase):
    def test_overlapping_ranges_count_a_pixel_once(self):
        image = np.full((100, 100, 3), (255, 85, 0), dtype=np.uint8)
        _, names, percent = detect_and_circle_filters(image)
        self.assertIn('Blue Filter', names)
        self.assertIn('Cool Filter', names)
        self.assertEqual(percent, 100.0)

    def test_isolated_pixel_is_ignored(self):
        image = np.full((100, 100, 3), 255, dtype=np.uint8)
        image[0, 0] = (255, 85, 0)
        self.assertEqual(detect_and_circle_filters(image)[2], 0.0)


if __name__ == '__main__':
    unittest.main()
