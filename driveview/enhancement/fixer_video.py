"""Encode an ordered D render, optionally applying NVIDIA Fixer and stabilization."""

import argparse
import re
import subprocess
import sys
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from PIL import Image

from driveview.rendering.evidence import evidence_file, fixer_input, protect_evidence


def source_frames(folder):
    numbered = []
    for path in folder.glob("frame-*.png"):
        match = re.fullmatch(r"frame-(\d+)\.png", path.name)
        if match:
            numbered.append((int(match[1]), path))
    numbered.sort()
    if not numbered or any(b[0] != a[0] + 1 for a, b in pairwise(numbered)):
        raise ValueError("Expected consecutively numbered frame-*.png files")
    return [p for _, p in numbered]


def finish_pair(original, fixed, previous, cv2):
    """Stabilize the low frequencies of the model output on reliable correspondences."""
    if previous is None:
        return fixed
    old_original, old_fixed = previous
    height, width = original.shape[:2]
    small = (max(1, width // 2), max(1, height // 2))
    if min(small) < 16:
        return fixed
    gray = [
        cv2.resize(
            cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), small, interpolation=cv2.INTER_AREA
        )
        for a in (original, old_original)
    ]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    scale = np.array([width / small[0], height / small[1]], dtype="f4")
    backward = cv2.resize(dis.calc(*gray, None), (width, height)) * scale
    forward = cv2.resize(dis.calc(gray[1], gray[0], None), (width, height)) * scale
    yy, xx = np.indices((height, width), dtype="f4")
    xy = np.dstack((xx, yy)) + backward

    def warp(image):
        return cv2.remap(
            image, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    valid = (
        (xy[..., 0] > 1)
        & (xy[..., 0] < width - 2)
        & (xy[..., 1] > 1)
        & (xy[..., 1] < height - 2)
    )
    round_trip = np.linalg.norm(backward + warp(forward), axis=2)
    difference = np.abs(original.astype("f4") - warp(old_original).astype("f4")).mean(
        axis=2
    )
    confidence = (
        valid
        * np.clip((1.5 - round_trip) / 0.75, 0, 1)
        * np.clip((24 - difference) / 12, 0, 1)
    )
    # Retain the current fine edges. Only the preceding, unfiltered result
    # contributes, so a missed occlusion cannot propagate down the sequence.
    shift = warp(old_fixed).astype("f4") - fixed.astype("f4")
    low = cv2.GaussianBlur(shift * confidence[..., None], (0, 0), 1.5)
    mass = cv2.GaussianBlur(confidence, (0, 0), 1.5)
    correction = np.clip(low / np.maximum(mass[..., None], 1e-5), -16, 16)
    return (
        np.rint(fixed + 0.42 * confidence[..., None] * correction)
        .clip(0, 255)
        .astype("u1")
    )


def encode(frames, fixed_folder, target, fps, stabilize):
    cv2 = None
    if stabilize:
        import cv2
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".fixer-") as temporary:
        pending = Path(temporary) / "output.mp4"
        previous = None
        with av.open(
            str(pending), "w", options={"movflags": "+faststart"}
        ) as container:
            stream = container.add_stream("libx264", rate=fps)
            stream.options = {"crf": "17"}
            stream.pix_fmt = "yuv420p"
            with Image.open(frames[0]) as first:
                width, height = first.size
            stream.width = width + width % 2
            stream.height = height + height % 2
            for index, path in enumerate(frames):
                with (
                    Image.open(path) as original_image,
                    Image.open(fixed_folder / path.name) as fixed_image,
                ):
                    if original_image.size != (width, height) or fixed_image.size != (
                        width,
                        height,
                    ):
                        raise ValueError(f"Resolution mismatch in {path.name}")
                    fixed = np.asarray(fixed_image.convert("RGB"))
                    mask_path = evidence_file(path)
                    if stabilize or mask_path is not None:
                        original = np.asarray(original_image.convert("RGB"))
                    if mask_path is not None:
                        fixed = protect_evidence(original, fixed, mask_path)
                    if stabilize:
                        result = finish_pair(original, fixed, previous, cv2)
                        previous = (original, fixed)
                        if mask_path is not None:
                            result = protect_evidence(original, result, mask_path)
                    else:
                        result = fixed
                if width % 2 or height % 2:
                    result = np.pad(
                        result, ((0, height % 2), (0, width % 2), (0, 0)), mode="edge"
                    )
                frame = av.VideoFrame.from_ndarray(result, format="rgb24")
                frame.pts = index
                frame.time_base = 1 / fps
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        pending.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--as-rendered", action="store_true", help="Encode the render directly without Fixer"
    )
    mode.add_argument(
        "--fixed-frames", type=Path, help="Existing Fixer PNGs with matching names"
    )
    mode.add_argument(
        "--fixer-repo", type=Path, help="Upstream Fixer checkout in its GPU environment"
    )
    parser.add_argument("--checkpoint", type=Path, help="Upstream pretrained_fixer.pkl")
    parser.add_argument("--model-python", default=sys.executable)
    parser.add_argument("--fps", type=Fraction, default=Fraction(10))
    parser.add_argument(
        "--stabilize",
        action="store_true",
        help="Use causal optical flow (requires OpenCV)",
    )
    args = parser.parse_args()
    if args.fps <= 0 or bool(args.fixer_repo) != bool(args.checkpoint):
        parser.error(
            "Use a positive fps and supply --checkpoint with --fixer-repo only"
        )
    frames = source_frames(args.frames)
    if args.as_rendered or args.fixed_frames is not None:
        corrected = args.frames if args.as_rendered else args.fixed_frames
        encode(frames, corrected, args.output, args.fps, args.stabilize)
        return
    with TemporaryDirectory(prefix="fixer-frames-") as work:
        root = Path(work)
        inputs = root / "input"
        inputs.mkdir()
        for frame in frames:
            (inputs / frame.name).symlink_to(fixer_input(frame).resolve())
        script = args.fixer_repo.resolve() / "src" / "inference_pretrained_model.py"
        subprocess.run(
            [
                args.model_python,
                str(script),
                "--model",
                str(args.checkpoint.resolve()),
                "--input",
                str(inputs),
                "--output",
                str(root / "fixed"),
                "--resolution",
                "1024",
                "--timestep",
                "250",
                "--batch_size",
                "1",
                "--warmup-iters",
                "0",
            ],
            cwd=script.parent.parent,
            check=True,
        )
        encode(frames, root / "fixed", args.output, args.fps, args.stabilize)


if __name__ == "__main__":
    main()
