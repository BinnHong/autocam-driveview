import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import RigidTransform

from driveview.rendering.pavement import add_pavement_grain


class PavementTest(unittest.TestCase):
    def test_only_unobserved_ground_receives_repeatable_grain(self):
        x, y = np.meshgrid(np.linspace(-5, 3, 128), np.linspace(-5, 5, 160))
        xy = np.stack((x, y), axis=-1)
        weights = np.where(abs(y) < 1.1, 0, 0.6)
        road = x < 2.5
        photo = np.random.default_rng(42).normal(95, 5, xy.shape[:2]).astype("f4")
        photo[weights == 0] = 95
        rgb = np.repeat(photo[:, :, None], 3, axis=2)
        identity = RigidTransform.identity()
        scene = SimpleNamespace(
            plane=np.zeros(3), history=[(SimpleNamespace(pose=identity), identity)]
        )
        first = add_pavement_grain(scene, xy, road, weights, rgb.copy())
        second = add_pavement_grain(scene, xy, road, weights, rgb.copy())
        protected = (weights > 0) | ~road
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[protected], rgb[protected])
        self.assertGreater(np.std(first[~protected] - rgb[~protected]), 1)
        scene.history = ()
        np.testing.assert_array_equal(
            add_pavement_grain(scene, xy, road, weights, rgb.copy()), rgb
        )
