"""Package the documented CPU Fixer run as the MP4, preview GIF and provenance manifest."""

import argparse
import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fetch import REVISION as DATA_REVISION

from examples.verify_video import sha256_file, verify
from driveview.enhancement.fixer_video import encode, source_frames
from driveview.rendering.reality import D_ELEVATION
from tools.fixer_cpu.prepare import REVISION as FIXER_REVISION
from tools.fixer_cpu.prepare import WEIGHTS


def pixel_digest(path):
    with Image.open(path) as image:
        if image.size != (960, 600):
            raise ValueError(f"Unexpected size for {path}")
        return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def package(source, fixed, output):
    sensors = json.loads((source / "sensors.json").read_text())
    if sensors.get("style", "photo") != "photo":
        raise ValueError("The original Fixer demo uses python -m driveview.pipelines.render_clip --style photo")
    inputs = source_frames(source)
    if (sensors["dataset"], sensors["clip_id"], sensors["first_spin"]) != (
        "pandaset",
        "097",
        30,
    ):
        raise ValueError("Expected PandaSet 097 starting at spin 30")
    if len(inputs) != 50 or len(sensors["frames"]) != 50:
        raise ValueError("Expected 50 rendered frames and sensor records")
    frames = []
    for index, (path, record) in enumerate(zip(inputs, sensors["frames"], strict=True)):
        history = record["history_us"]
        if path.name != record["file"] or record["cameras"] != 6 or len(history) != 4:
            raise ValueError(f"Incomplete sensor record for frame {index}")
        if any(
            abs(b - a - 100_000) > 2_000
            for a, b in zip(history, history[1:] + [record["time_us"]])
        ):
            raise ValueError(f"Unexpected input timing at frame {index}")
        original = pixel_digest(path)
        corrected = pixel_digest(fixed / path.name)
        if original == corrected:
            raise ValueError(f"Frame {index} is identical to its pre-Fixer input")
        frames.append(
            dict(
                index=index,
                **record,
                input_rgb_sha256=original,
                fixed_rgb_sha256=corrected,
            )
        )
    if len({r["fixed_rgb_sha256"] for r in frames}) != len(frames):
        raise ValueError("Repeated Fixer frame in the sequence")

    output.mkdir(parents=True, exist_ok=True)
    video = output / "urban-D-fixer.mp4"
    encode(inputs, fixed, video, Fraction(10), False)
    manifest = {
        "dataset": "PandaSet",
        "sequence": "097",
        "first_spin": 30,
        "last_spin": 79,
        "dataset_revision": DATA_REVISION,
        "view": {
            "height_above_road_m": 6.8,
            "distance_behind_rear_bumper_m": 7.6,
            "yaw_deg": 0,
            "pitch_down_deg": D_ELEVATION,
        },
        "fixer": {
            "repository": "nvidia/Fixer",
            "revision": FIXER_REVISION,
            "pretrained_fixer_sha256": WEIGHTS["pretrained/pretrained_fixer.pkl"],
            "tokenizer_sha256": WEIGHTS["base/tokenizer_fast.pth"],
            "inference_size": [1024, 576],
            "timestep": 250,
            "dtype": "bfloat16",
            "device": "CPU",
            "passes_per_frame": 1,
            "temporal_stabilization": False,
        },
        "video": {
            "file": video.name,
            "size": [960, 600],
            "fps": 10,
            "frame_count": len(frames),
            "sha256": sha256_file(video),
        },
        "frames": frames,
    }
    manifest_path = output / "urban-run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    verify(video, manifest_path, fixed)
    preview = output / "urban-preview.gif"
    graph = (
        "[0:v]scale=480:300:flags=lanczos,split[a][b];"
        "[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-threads",
            "1",
            "-filter_complex_threads",
            "1",
            "-i",
            str(video),
            "-filter_complex",
            graph,
            "-threads",
            "1",
            "-loop",
            "0",
            str(preview),
        ],
        check=True,
    )
    with Image.open(preview) as gif:
        if gif.size != (480, 300) or gif.n_frames != len(frames):
            raise ValueError("Preview does not match the full sequence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rendered", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.rendered, args.fixed, args.output)
