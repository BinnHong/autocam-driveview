import unittest
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import RigidTransform

from driveview.rendering.multiview import RoadHistory, add_road_photographs
from driveview.perception.tracking import DrivingScene, Object
from driveview.rendering.reality import Camera, Scene
from driveview.datasets.calibration import Pinhole
from driveview.rendering.vehicle_surfaces import accumulate_vehicle_points


class MultiviewTest(unittest.TestCase):
    def setUp(self):
        image = np.full((96, 96, 3), [200, 100, 50], "u1")
        model = Pinhole(96, 96, [[44, 0, 48], [0, 44, 48], [0, 0, 1]])
        # A downward-facing reference camera three metres above the ground.
        extrinsic = np.diag([1.0, -1.0, -1.0, 1.0])
        extrinsic[:3, 3] = [4.0, 0.0, 3.0]
        camera = Camera(image, model, RigidTransform.from_matrix(extrinsic))
        self.frame = Scene(
            100_000,
            np.array([[4.0, 0.0, 0.0]]),
            np.zeros((1, 3), "u1"),
            1,
            1,
            (camera,),
            (np.full((8, 8), 3.0),),
            np.zeros(3),
        )

    def test_causal_window_and_snapshots(self):
        history = RoadHistory()
        pose = RigidTransform.identity()
        frames = []
        for i in range(7):
            frame = replace(self.frame, timestamp_us=i * 100000)
            history.attach(frame, pose)
            frames.append(frame)
        self.assertEqual([len(f.history) for f in frames], [0, 1, 2, 3, 4, 4, 4])
        self.assertEqual(
            [e.timestamp_us for e, _ in frames[-1].history],
            [200000, 300000, 400000, 500000],
        )
        for t in (1_200_000, 100_000):
            frame = replace(self.frame, timestamp_us=t)
            history.attach(frame, pose)
            self.assertFalse(frame.history)

    def test_motion_depth_and_current_confidence_gate_old_color(self):
        h = RoadHistory()
        h.attach(self.frame, RigidTransform.identity())
        frame = replace(
            self.frame, timestamp_us=200000, xyz=np.array([[3.0, 0.0, 0.0]])
        )
        h.attach(frame, RigidTransform.from_translation([1, 0, 0]))
        pts = np.array(
            [[3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.8], [7.0, 0.0, 0.0]]
        )
        distance = np.ones((1, 4))
        weight = np.array([0.0, 0.3, 0.0, 0.0])
        rgb = np.zeros((4, 3))
        add_road_photographs(frame, pts, distance, distance, weight, rgb)
        self.assertGreater(weight[0], 0.03)
        np.testing.assert_allclose(rgb[0] / weight[0], [200, 100, 50])
        np.testing.assert_array_equal(weight[1:], [0.3, 0.0, 0.0])
        old, xf = frame.history[0]
        frame.history = ((replace(old, visibility=(np.full((8, 8), 1.0),)), xf),)
        weight[:] = 0
        add_road_photographs(frame, pts, distance, distance, weight, np.zeros((4, 3)))
        self.assertFalse(weight.any())

    def test_an_adjacent_historical_return_cannot_supply_a_missing_source_cell(self):
        raw = np.full((8, 8), 3.0)
        raw[4, 4] = np.inf
        history = RoadHistory()
        history.attach(replace(self.frame, visibility=(raw,)), RigidTransform.identity())
        frame = replace(self.frame, timestamp_us=200_000)
        history.attach(frame, RigidTransform.identity())
        pts = np.array([[4., 0., 0.]])
        distance = np.ones((1, 1))
        weight = np.zeros(1)
        add_road_photographs(frame, pts, distance, distance, weight, np.zeros((1, 3)),
                             eligible_road=np.ones((1, 1), dtype=bool))
        self.assertEqual(weight[0], 0)

    def test_vehicle_returns_are_unsmoothed_causal_and_require_a_current_detection(self):
        side, height = np.meshgrid(np.arange(-.6, .61, .2), np.arange(.55, 1.4, .2))
        body = np.column_stack([np.full(side.size, 12.), side.ravel(), height.ravel()])
        landmark = Object("car", np.array([12., 0.]), 0., 4.5, 1.85, .9)
        visible = DrivingScene([(5, landmark)], [], [], observed_vehicle_ids=frozenset({5}))
        first = replace(self.frame, xyz=body, returns=len(body), driving=visible)
        history = RoadHistory()
        history.attach(first, RigidTransform.identity())
        newer = replace(first, timestamp_us=200_000, xyz=body - [1., 0., 0.])
        history.attach(newer, RigidTransform.from_translation([1., 0., 0.]))
        pooled = accumulate_vehicle_points(5, newer.vehicle_points[5], newer)
        np.testing.assert_allclose(pooled, np.vstack([newer.xyz, newer.xyz]))
        moved = newer.vehicle_points[5] + [3., 0., 0.]
        np.testing.assert_array_equal(accumulate_vehicle_points(5, moved, newer), moved)
        held = replace(newer, timestamp_us=300_000, driving=DrivingScene([(5, landmark)], [], []))
        history.attach(held, RigidTransform.from_translation([1., 0., 0.]))
        self.assertFalse(held.vehicle_points)
