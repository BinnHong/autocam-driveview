import unittest
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import RigidTransform

from driveview.rendering.multiview import RoadHistory
from driveview.rendering.reality import Camera, Scene
from driveview.rendering.road_photos import add_camera_road
from driveview.datasets.calibration import Pinhole


class RoadPhotoTest(unittest.TestCase):
    def setUp(self):
        image = np.full((96, 96, 3), [102, 94, 83], dtype="u1")
        model = Pinhole(96, 96, [[64, 0, 48], [0, 64, 48], [0, 0, 1]])
        transform = np.diag([1., -1., -1., 1.])
        transform[:3, 3] = [4, 0, 3]
        self.camera = Camera(image, model, RigidTransform.from_matrix(transform))
        y, x = np.indices((8, 8))
        self.depth = 3 * np.sqrt(1 + ((12*x + 6 - 48)/64)**2 + ((12*y + 6 - 48)/64)**2)
        self.xyz = np.array([[4., 0., 0.], [4.5, 0., 0.]])
        self.scene = Scene(100_000, self.xyz, np.zeros((2, 3), "u1"), 2, 2,
                           (self.camera,), (self.depth,), np.zeros(3))

    def project(self, scene, point=(4., 0., 0.), *, foreground=np.inf, weight=0.):
        depth = np.array([[foreground]])
        ground = np.array([[8.]])
        rgb = np.zeros((1, 3))
        total = np.array([weight], dtype="f4")
        mask = add_camera_road(scene, scene.xyz, np.array([point]), depth, ground, ground, total, rgb)
        return mask.item(), rgb[0] / max(total[0], 1e-8)

    def test_road_in_a_source_depth_gap_uses_the_photograph(self):
        self.depth[4, 4] = np.inf
        self.camera.image[48, 48] = [115, 103, 90]
        accepted, rgb = self.project(self.scene)
        self.assertTrue(accepted)
        np.testing.assert_allclose(rgb, self.camera.image[48, 48], atol=1e-4)
        self.camera.image[48, 48] = [230, 25, 14]
        self.assertFalse(self.project(self.scene)[0])

    def test_foreground_unseen_ground_and_existing_evidence_are_protected(self):
        self.assertFalse(self.project(self.scene, foreground=5.)[0])
        self.assertFalse(self.project(self.scene, weight=0.5)[0])
        self.assertFalse(self.project(self.scene, point=(24., 0., 0.))[0])
        self.assertFalse(self.project(replace(self.scene, plane=None))[0])
        self.assertFalse(self.project(replace(self.scene, cameras=(), visibility=()))[0])
        curb = replace(self.scene, xyz=np.vstack([self.xyz, [4.1, 0., 0.22]]))
        self.assertFalse(self.project(curb)[0])
        self.depth[4, 3] = 1.0
        self.assertFalse(self.project(self.scene)[0])

    def test_history_recovers_aligned_pavement_and_prefers_a_current_exposure(self):
        self.camera.image[48, 48] = [130, 138, 142]
        history = RoadHistory()
        history.attach(self.scene, RigidTransform.identity())
        current = replace(self.scene, timestamp_us=200_000, xyz=self.xyz - [1, 0, 0], visibility=(None,))
        history.attach(current, RigidTransform.from_translation([1., 0., 0.]))
        accepted, rgb = self.project(current, point=(3., 0., 0.))
        self.assertTrue(accepted)
        np.testing.assert_allclose(rgb, [130, 138, 142], atol=1e-4)
        camera = replace(self.camera, image=np.full_like(self.camera.image, 85))
        accepted, rgb = self.project(replace(current, cameras=(camera,), visibility=(self.depth,)), point=(3., 0., 0.))
        self.assertTrue(accepted)
        np.testing.assert_allclose(rgb, [85, 85, 85], atol=1e-4)
