import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from driveview.rendering.evidence import EGO, LIDAR, NEAR_COMPLETED, PHOTO, ROAD_PHOTO, UNKNOWN, fixer_input, protect_evidence
from driveview.rendering.reality import EGO_CENTER_X, near_field
from driveview.pipelines.render_clip import render_sequence
from tests.fixtures import write_fixture


class HybridTest(unittest.TestCase):
    def test_distance_uses_the_measured_surface_then_ground_and_tracks_the_ego_center(self):
        eye = np.array([EGO_CENTER_X + 20, 0., 6.])
        rays = np.array([[[-1., 0., -.2], [-1., 0., -.2], [-1., 0., -.2], [-1., 0., .2], [0., 1., 0.]]])
        depth = np.array([[8., 4., np.inf, np.inf, 1.]])
        ground = np.array([[np.inf, 20., 20., np.inf, np.inf]])
        np.testing.assert_array_equal(near_field(eye, rays, depth, ground, 12.), [[True, False, True, False, False]])
        with self.assertRaises(ValueError):
            near_field(eye, rays, depth, ground, np.nan)

    def test_fixer_edits_only_near_and_uses_the_full_frame_as_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "evidence").mkdir()
            labels = np.array([[UNKNOWN, PHOTO, EGO, LIDAR, ROAD_PHOTO, NEAR_COMPLETED]], "u1")
            metadata = PngInfo()
            metadata.add_text("render_style", "hybrid")
            source = root / "frame-00.png"
            path = root / "evidence" / source.name
            Image.fromarray(labels).save(path, pnginfo=metadata)
            original = np.full((1, 6, 3), 40, "u1")
            corrected = np.full_like(original, 200)
            expected = np.repeat([[0, 40, 200, 40, 40, 200]], 3, axis=0).T
            np.testing.assert_array_equal(protect_evidence(original, corrected, path)[0], expected)
            with self.assertRaisesRegex(ValueError, "Missing hybrid completion"):
                fixer_input(source)
            context = root / "completion" / source.name
            context.parent.mkdir()
            Image.fromarray(corrected).save(context)
            self.assertEqual(fixer_input(source), context)

    def test_default_clip_matches_both_source_views_on_their_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_fixture(root)
            output = root / "hybrid"
            # The synthetic recording has no road users. Supply that detector result
            # so this compositing test can run before the example weights are fetched.
            with patch("driveview.perception.tracking.detect", return_value=[]):
                render_sequence(root, "test", output, 0, 1)
            manifest = json.loads((output / "sensors.json").read_text())
            self.assertEqual((manifest["style"], manifest["near_radius_m"]), ("hybrid", 12.))
            frame = output / manifest["frames"][0]["file"]
            render_sequence(root, "test", root / "road", 0, 1, style="road")

            def read(path):
                with Image.open(path) as im:
                    return np.asarray(im)

            rgb = read(frame)
            labels = read(output / "evidence" / frame.name)
            near = (labels == NEAR_COMPLETED) | (labels == EGO)
            self.assertTrue((labels == NEAR_COMPLETED).any())
            self.assertTrue((labels == UNKNOWN).any())
            np.testing.assert_array_equal(rgb[near], read(fixer_input(frame))[near])
            supported_far = ~near & (labels != UNKNOWN)
            np.testing.assert_array_equal(rgb[supported_far], read(root / "road" / frame.name)[supported_far])
            self.assertTrue(np.all(rgb[labels == UNKNOWN] == 0))
