"""Check the encoded release against its manifest and optional lossless Fixer frames."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(video, manifest_path, fixed_dir=None):
    manifest = json.loads(manifest_path.read_text())
    settings, records = manifest["video"], manifest["frames"]
    if sha256_file(video) != settings["sha256"]:
        raise ValueError("MP4 checksum mismatch")
    fps = Fraction(settings["fps"])
    width, height = settings["size"]
    count = 0
    max_error = 0.0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if (stream.codec_context.name, stream.codec_context.format.name) != (
            "h264",
            "yuv420p",
        ):
            raise ValueError("Unexpected video codec or pixel format")
        if (
            stream.average_rate != fps
            or stream.duration * stream.time_base != len(records) / fps
        ):
            raise ValueError("Unexpected video rate or duration")
        for index, frame in enumerate(container.decode(stream)):
            if index >= len(records) or (frame.width, frame.height) != (width, height):
                raise ValueError("Unexpected frame count or size")
            record = records[index]
            if record["index"] != index or frame.pts * frame.time_base != index / fps:
                raise ValueError(
                    f"Unexpected frame order or presentation time at {index}"
                )
            if fixed_dir:
                with Image.open(fixed_dir / record["file"]) as png:
                    rgb = np.asarray(png.convert("RGB"))
                if (
                    hashlib.sha256(rgb.tobytes()).hexdigest()
                    != record["fixed_rgb_sha256"]
                ):
                    raise ValueError(f"Fixer output checksum mismatch at {index}")
                error = np.abs(
                    frame.to_ndarray(format="rgb24").astype("int16") - rgb
                ).mean()
                if error > 4:
                    raise ValueError(
                        f"Encoded frame {index} differs from its source by {error:.2f}/255"
                    )
                max_error = max(max_error, float(error))
            count += 1
    if count != len(records) or count != settings["frame_count"]:
        raise ValueError("Incomplete video")
    print(f"Verified {count} H.264 frames, {width} x {height}, {fps} fps.")
    if fixed_dir:
        print(f"Largest frame-average RGB encoding error: {max_error:.2f}/255.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--fixed-dir", type=Path)
    args = parser.parse_args()
    verify(args.video, args.manifest, args.fixed_dir)
