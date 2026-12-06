import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

from driveview.rendering.evidence import MATTE, PHOTO
from driveview.enhancement.fixer_video import encode, source_frames


class FixerVideoTest(unittest.TestCase):
    def test_external_enhancement_and_stabilization_cannot_paint_unknown_regions(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            fixed = root / "corrected"
            fixed.mkdir()
            masks = root / "evidence"
            masks.mkdir()
            name = "frame-00.png"
            Image.new("RGB", (64, 48), MATTE).save(root / name)
            Image.new("RGB", (64, 48), "white").save(fixed / name)
            labels = np.zeros((48, 64), dtype="u1")
            labels[:, 32:] = PHOTO
            Image.fromarray(labels).save(masks / name)

            def spill_across_edge(original, corrected, previous, cv2):
                np.testing.assert_array_equal(corrected[20, 10], MATTE)
                return np.full_like(original, 200)

            with patch.dict("sys.modules", cv2=object()), patch("driveview.enhancement.fixer_video.finish_pair", spill_across_edge):
                encode([root / name], fixed, root / "out.mp4", Fraction(10), True)
            with av.open(str(root / "out.mp4")) as video:
                frame = next(video.decode(video=0)).to_ndarray(format="rgb24")
            np.testing.assert_allclose(frame[20, 10], MATTE, atol=3)
            np.testing.assert_allclose(frame[20, 50], [200] * 3, atol=3)

    def test_rate_frame_order_and_recovery_from_incomplete_model_output(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            fixed = root / "corrected"
            fixed.mkdir()
            for n in (11, 9, 10):
                name = f"frame-{n}.png"
                Image.new("RGB", (32, 24), (n, 0, 0)).save(root / name)
                Image.new("RGB", (32, 24), ((n - 9) * 90, 0, 0)).save(fixed / name)
            frames = source_frames(root)
            target = root / "result.mp4"
            encode(frames, fixed, target, Fraction(10), False)
            with av.open(str(target)) as container:
                decoded = list(container.decode(video=0))
            self.assertEqual(
                [frame.pts * frame.time_base for frame in decoded],
                [0, Fraction(1, 10), Fraction(1, 5)],
            )
            red = [f.to_ndarray(format="rgb24")[:, :, 0].mean() for f in decoded]
            self.assertLess(red[0], red[1])
            self.assertLess(red[1], red[2])
            complete = target.read_bytes()
            (fixed / frames[-1].name).unlink()
            with self.assertRaises(FileNotFoundError):
                encode(frames, fixed, target, Fraction(10), False)
            self.assertEqual(target.read_bytes(), complete)
