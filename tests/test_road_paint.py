import unittest

import numpy as np
from scipy.spatial import cKDTree

from driveview.rendering.road_paint import find_bridges, shade_bridges


class RoadPaintTest(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(4.0, -4.0, -0.05)
        self.y = np.arange(4.0, -4.0, -0.05)
        self.yy, self.xx = np.meshgrid(self.y, self.x)
        self.xy = np.stack((self.xx, self.yy), axis=-1)
        self.valid = np.ones_like(self.xx)
        self.valid[abs(self.yy) < 1.3] = 0
        self.rgb = np.full((*self.xx.shape, 3), 80, "u1")
        self.rgb[abs(self.xx - 0.04 * self.yy) < 0.24] = 160
        self.rgb[self.valid == 0] = 0

    def detect(self, weight, colour):
        return find_bridges(self.x, self.y, weight, colour)

    def test_two_matching_ends_interpolate_only_free_unobserved_ground(self):
        bridges = self.detect(self.valid, self.rgb)
        self.assertEqual(len(bridges), 1)
        image = np.full((*self.xx.shape, 3), 80, "f4")
        ground = self.yy < 0.8
        obstacles = cKDTree([[0, 0]])
        out, changed = shade_bridges(
            bridges, self.xy, ground, self.valid, image, obstacles
        )
        self.assertTrue(changed.any())
        self.assertFalse(changed[~ground | (self.valid > 0)].any())
        self.assertFalse(changed[np.hypot(self.xx, self.yy) < 0.44].any())
        self.assertTrue(np.all(abs(self.xx[changed] - 0.04 * self.yy[changed]) < 0.29))
        np.testing.assert_array_equal(out[~changed], image[~changed])
        np.testing.assert_array_equal(image, 80)

    def test_one_measured_end_and_measured_negative_road_do_not_bridge(self):
        single = self.valid.copy()
        single[self.yy > 0] = 0
        self.assertEqual(self.detect(single, self.rgb), [])
        valid, rgb = self.valid.copy(), self.rgb.copy()
        centre = abs(self.yy) < 0.25
        rgb[centre], valid[centre] = 80, 1
        self.assertEqual(self.detect(valid, rgb), [])

    def test_narrow_longitudinal_dashes_do_not_bridge(self):
        rgb = np.full_like(self.rgb, 80)
        for side in (-2.0, 2.0):
            rgb[(abs(self.yy - side) < 0.08) & (np.cos(self.xx * 2) > 0)] = 180
        rgb[self.valid == 0] = 0
        self.assertEqual(self.detect(self.valid, rgb), [])

    def test_short_separated_ends_must_share_position_and_paint_contrast(self):
        # Opposite camera views can give short measured segments different
        # tangents, even though one straight line lies inside both painted bands.
        valid = (abs(self.yy) > 2.6).astype(float)
        mid = np.where(self.yy < 0, -0.09 * (self.yy + 3.3), 0.09 * (self.yy - 3.3))
        paint = abs(self.xx - mid) < 0.22
        rgb = np.full_like(self.rgb, 80)
        rgb[paint] = 160
        rgb[valid == 0] = 0
        self.assertEqual(len(self.detect(valid, rgb)), 1)
        rgb[paint & (self.yy > 0)] = 112
        self.assertEqual(self.detect(valid, rgb), [])
