import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
from PIL import Image

from fixer_video import encode, source_frames


class FixerVideoTest(unittest.TestCase):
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
