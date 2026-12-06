import unittest

import numpy as np
from scipy.spatial.transform import RigidTransform

from driveview.perception.landmarks import (
    intersect_walls,
    sidewalk_patch,
    triangulate_tracks,
    vertical_patches,
)


class Pinhole:
    def ray2pixel(self, points):
        return 600 * points[:, :2] / points[:, 2, None]

    def pixel2ray(self, pixels):
        return np.column_stack((pixels / 600, np.ones(len(pixels))))


class StaticLandmarkTests(unittest.TestCase):
    def test_world_point_and_missing_observation(self):
        poses = [RigidTransform.from_translation([x, 0, 0]) for x in (0, 1, 2)]
        world = np.array([[4.0, 1.0, 35.0], [5.0, 2.0, 40.0]])
        model = Pinhole()
        pixels = np.array([model.ray2pixel(p.inv().apply(world)) for p in poses])
        pixels[1, 1] = np.nan
        ids, points = triangulate_tracks(pixels, poses, model)
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_allclose(points, world[:1], atol=1e-7)
        ids, _ = triangulate_tracks(
            np.repeat(pixels[:1], 3, axis=0), [poses[0]] * 3, model
        )
        self.assertEqual(len(ids), 0)

    def test_wall_and_raised_pavement_have_bounded_support(self):
        y, z = np.mgrid[-2.5:2.6:0.25, 0:3.1:0.25]
        wall = np.column_stack((np.full(y.size, 10), y.ravel(), z.ravel()))
        patches = vertical_patches(wall)
        eye = np.array([0.0, 0.0, 1.0])
        rays = np.array([[[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]])
        depth = intersect_walls(eye, rays, patches)
        np.testing.assert_allclose(depth[0, 0], 10.0)
        self.assertTrue(np.isinf(depth[0, 1]))
        x, y = np.mgrid[0:5:0.3, 4:8:0.3]
        pavement = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.14)))
        plane, support = sidewalk_patch(pavement, np.zeros(3))
        np.testing.assert_allclose(plane, [0, 0, 0.14], atol=1e-7)
        self.assertGreater(support.query([25, 5])[0], 10)
