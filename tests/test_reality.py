import tempfile
import unittest
from pathlib import Path

import DracoPy
import numpy as np
import pandas as pd

from driveview.datasets.pai import clip_frames, clip_packets, past_trajectory
from driveview.rendering.reality import render
from driveview.web.server import packet
from driveview.rendering.surfaces import scan_depth
from tests.fixtures import write_fixture


class RealityTest(unittest.TestCase):
    def test_spin_range_keeps_the_matching_camera_exposure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            write_fixture(path)
            full = list(clip_packets(path, "test"))
            selected = list(clip_packets(path, "test", first_spin=1, stop_spin=2))
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0][0], full[1][0])
            np.testing.assert_array_equal(selected[0][1], full[1][1])
            np.testing.assert_array_equal(selected[0][3][0].image, full[1][3][0].image)

    def test_surface_interpolation_respects_depth_edges(self):
        screen = np.array([[10, 10, 8], [18, 10, 8], [10, 18, 8]], dtype="f4")
        self.assertEqual(scan_depth(screen, (320, 200))[12, 12], 8)
        screen[2, 2] = 24
        depth = scan_depth(screen, (320, 200))
        self.assertTrue(np.isinf(depth[12, 12]))
        self.assertEqual(depth[18, 10], 24)

    def test_road_edge_rejects_a_curtain_but_preserves_a_wall_and_slope(self):
        screen = np.array([[10, 10, 12], [18, 10, 12], [10, 18, 13]], dtype="f4")
        plane = np.array([0.05, 0, 0])
        road = np.array([[12, 0, .60], [12, .25, .60], [13, 0, .65]])
        for world in (road, np.array([[12, 0, .60], [12, .25, .60], [12, 0, 1.35]])):
            self.assertTrue(np.isfinite(scan_depth(screen, (320, 200), world=world, plane=plane)[12, 12]))
        separated = road.copy()
        separated[2, 2] += .7
        depth = scan_depth(screen, (320, 200), world=separated, plane=plane)
        self.assertTrue(np.isinf(depth[12, 12]))
        np.testing.assert_array_equal(depth[[10, 10, 18], [10, 18, 10]], screen[:, 2])

    def test_pai_spin_with_named_point_attributes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            write_fixture(path)
            points = np.array([[9.0, 0.0, 0.0], [9.0, 0.2, 0.1], [9.0, 0.3, 0.2]])
            attributes = {
                "intensity": np.array([[0], [100], [255]], dtype="u1"),
                "timestamp": np.array([[100010], [100040], [100080]], dtype="u4"),
            }
            blob = DracoPy.encode(points, generic_attributes=attributes)
            pd.DataFrame({
                "spin_index": [0],
                "spin_start_timestamp": [100000],
                "spin_end_timestamp": [100090],
                "draco_encoded_pointcloud": [blob],
            }).to_parquet(path / "test.lidar_top_360fov.parquet")
            frame, = clip_frames(path, "test")
            self.assertEqual((frame.timestamp_us, frame.returns, frame.textured), (100080, 3, 3))

    def test_two_pai_spins_change_the_view(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            write_fixture(path)
            frames = clip_frames(path, "test")
            first = next(frames)
            second = next(frames)
            self.assertRaises(StopIteration, next, frames)
            self.assertLess(first.timestamp_us, second.timestamp_us)
            self.assertEqual(first.returns, 300)
            self.assertEqual(first.textured, 300)
            self.assertGreater(len(first.xyz), first.returns)
            self.assertGreater(first.rgb[0, 0], 200)
            self.assertGreater(second.rgb[0, 2], 200)
            a = np.asarray(render(first))
            b = np.asarray(render(second))
            self.assertGreater((a != b).any(axis=2).sum(), 500)

    def test_deskew_ignores_future_poses(self):
        with tempfile.TemporaryDirectory() as folder:
            motion = write_fixture(Path(folder))
            query = np.array([50000, 100000, 100005])
            a = past_trajectory(motion, 0, 100005)(query)
            motion.loc[motion.timestamp > 100005, "x"] = 10000
            b = past_trajectory(motion, 0, 100005)(query)
            np.testing.assert_allclose(a.translation[:, 0], [0.5, 1.0, 1.0])
            np.testing.assert_array_equal(a.translation, b.translation)

    def test_live_geometry_changes(self):
        data = {
            "timestamp_us": 11,
            "xyz": [[8, 2, 1], [9, 2, 1]],
            "intensity": [128, 240],
        }
        before = packet(data)
        data.update(timestamp_us=12, xyz=[[8, -2, 1], [9, -2, 1]])
        after = packet(data)
        self.assertNotEqual(render(before).tobytes(), render(after).tobytes())


if __name__ == "__main__":
    unittest.main()
