import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.spatial.transform import RigidTransform

from driveview.rendering.evidence import EGO, LIDAR, MATTE, PHOTO, ROAD_PHOTO, UNKNOWN, evidence_file, protect_evidence
from driveview.rendering.reality import Camera, _photograph, reconstruct, render
from driveview.pipelines.render_clip import render_sequence
from driveview.datasets.calibration import Pinhole
from tests.fixtures import write_fixture


class EvidenceTest(unittest.TestCase):
    def test_source_cell_requires_agreeing_depth_in_both_directions(self):
        camera = Camera(
            np.full((96, 96, 3), 128, "u1"),
            Pinhole(96, 96, [[48, 0, 48], [0, 48, 48], [0, 0, 1]]),
            RigidTransform.identity(),
        )
        points = np.array([[0, 0, 5], [0, 0, 10], [0, 0, 20], [0, 0, -1]])
        for depth, accepted in ((10, [False, True, False]), (np.inf, [False] * 3), (None, [False] * 3)):
            visibility = None if depth is None else np.full((8, 8), depth)
            ids, weight, _ = _photograph(camera, visibility, points, None, confirm_depth=True)
            np.testing.assert_array_equal(ids, [0, 1, 2])
            np.testing.assert_array_equal(weight > 0, accepted)

    def test_road_first_spin_distinguishes_confirmed_rgb_ego_and_unknown(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            write_fixture(data)
            run = data / "render"
            render_sequence(data, "test", run, 0, 1, style="road")
            manifest = json.loads((run / "sensors.json").read_text())
            self.assertEqual(manifest["style"], "road")
            frame, = manifest["frames"]
            self.assertEqual(frame["history_us"], [])
            with Image.open(run / frame["file"]) as rgb, Image.open(run / frame["evidence"]) as mask:
                labels = np.asarray(mask)
                self.assertEqual(set(np.unique(labels)), {UNKNOWN, PHOTO, EGO})
                self.assertEqual(frame["observed_photo_pixels"], np.count_nonzero(labels == PHOTO))
                self.assertTrue(np.all(np.asarray(rgb)[labels == UNKNOWN] == MATTE))

    def test_lidar_only_does_not_spread_or_fill_points(self):
        scene = reconstruct(1, [[20., 0., 3.], [20., 1., 3.]], [0, 255], ())
        rgb, mask = render(scene, return_evidence=True)
        self.assertEqual(np.count_nonzero(mask == LIDAR), 2)
        self.assertFalse((mask == PHOTO).any())
        self.assertTrue(np.all(np.asarray(rgb)[mask == UNKNOWN] == 0))

    def test_mask_survives_external_correction_and_missing_masks_fail_closed(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "frame-00.png"
            self.assertIsNone(evidence_file(path))
            (root / "sensors.json").write_text(json.dumps({"style": "observed"}))
            with self.assertRaisesRegex(ValueError, "Missing evidence"):
                evidence_file(path)
            masks = root / "evidence"
            masks.mkdir()
            mask = np.array([[UNKNOWN, PHOTO, EGO, LIDAR, ROAD_PHOTO]], dtype="u1")
            Image.fromarray(mask).save(masks / path.name)
            original = np.full((1, 5, 3), 22, "u1")
            fixed = np.full_like(original, 200)
            kept = protect_evidence(original, fixed, evidence_file(path))
            np.testing.assert_array_equal(kept[0], [MATTE, [200] * 3, [22] * 3, [22] * 3, [200] * 3])
            Image.fromarray(mask + 1).save(masks / path.name)
            with self.assertRaisesRegex(ValueError, "Invalid evidence"):
                protect_evidence(original, fixed, evidence_file(path))
