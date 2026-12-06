import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import RigidTransform

from driveview.perception.tracking import DrivingScene, Object, Perception, lane_observations, road_edges
from driveview.rendering.reality import Camera, Scene, render
from driveview.rendering.sensor_views import render_camera


class DrivingTest(unittest.TestCase):
    def test_scan_uses_only_measured_returns_and_responds_to_yaw(self):
        xyz = np.array([[8, 2, 1], [12, -3, 1], [9, 8, 1]], dtype="f4")
        scene = Scene(1, xyz, np.zeros_like(xyz, dtype="u1"), 2, 0)
        a = np.asarray(render(scene, size=(160, 100), style="scan"))
        scene.xyz[-1] = [15, 5, 2]
        b = np.asarray(render(scene, size=(160, 100), style="scan"))
        np.testing.assert_array_equal(a, b)
        c = np.asarray(render(scene, yaw=30, size=(160, 100), style="scan"))
        self.assertFalse(np.array_equal(a, c))

    def test_camera_overlays_correspond_to_displayed_exposure(self):
        pose = RigidTransform.identity()
        tele = Camera(np.full((90, 160, 3), 240, "u1"), None, pose, "camera_front_tele")
        wide = Camera(np.full((90, 160, 3), 50, "u1"), None, pose, "camera_front_wide")
        driving = DrivingScene(
            [], [], [], [[], [(np.array([30, 20, 80, 55]), 2, 0.90)]]
        )
        image = np.asarray(render_camera([tele, wide], None, driving, (160, 90)))
        np.testing.assert_array_equal(image[30, 40], [50, 50, 50])
        self.assertGreater(image[20, 30].mean(), 160)

    def test_no_markings_or_returns_leave_road_empty(self):
        plane = np.zeros(3)
        self.assertEqual(lane_observations([], plane), [])
        self.assertEqual(road_edges(np.empty((0, 3)), plane), [])

    @patch("driveview.perception.tracking.objects_from_scan")
    def test_stationary_car_keeps_id_as_ego_advances_then_expires(self, detect):
        tracker = Perception()
        empty, plane = np.empty((0, 3)), np.zeros(3)

        def update(time, travel, visible):
            detect.return_value = (
                [Object("car", np.array([12.0 - travel, 2.0]), 0.0, 4.55, 1.85, 0.85)]
                if visible
                else []
            )
            return tracker.update(
                time, empty, [], RigidTransform.from_translation([travel, 0, 0]), plane
            )

        first = update(100_000, 0, True)
        second = update(200_000, 1, True)
        held = update(300_000, 2, False)
        self.assertEqual([x.objects[0][0] for x in (first, second, held)], [1, 1, 1])
        self.assertEqual(second.observed_vehicle_ids, {1})
        self.assertFalse(held.observed_vehicle_ids)
        np.testing.assert_allclose(
            [x.objects[0][1].xy[0] for x in (first, second, held)], [12, 11, 10]
        )
        self.assertFalse(update(600_000, 5, False).objects)
