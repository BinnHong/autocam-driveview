"""Render a sequence of calibrated LiDAR scans from the forward-facing elevated D view."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from evidence import PHOTO, ROAD_PHOTO
from multiview import RoadHistory
from pai import clip_packets
from perception import Perception
from reality import D_ELEVATION, d_view_eye, reconstruct, render


def render_sequence(directory, clip_id, output, first_spin, count, dataset="pai", style="road"):
    history_length = 4
    if first_spin < 0 or count < 1:
        raise ValueError("Provide a nonnegative first spin and at least one output frame")
    if style not in ("road", "observed", "photo"):
        raise ValueError("Choose road, observed or photo")
    if style == "photo" and first_spin < history_length:
        raise ValueError("The completed photo sequence requires four earlier spins")
    warmup = min(first_spin, history_length)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Use an empty output directory: {output}")
    if style in ("road", "observed"):
        (output / "evidence").mkdir()
    history = RoadHistory(history_length)
    perception = Perception() if style == "photo" else None
    records = []
    reader = clip_packets
    if dataset == "pandaset":
        from pandaset_clip import packets as reader
    packets = reader(
        directory,
        clip_id,
        first_spin=first_spin - warmup,
        stop_spin=first_spin + count,
    )
    for index, (time_us, xyz, intensity, cameras, pose) in enumerate(
        packets, -warmup
    ):
        scene = reconstruct(time_us, xyz, intensity, cameras)
        if perception is not None:
            scene.driving = perception.update(
                time_us, scene.xyz[: scene.returns], cameras, pose, scene.plane
            )
        history.attach(scene, pose)
        if index < 0:
            continue
        history_times = [entry.timestamp_us for entry, _ in scene.history]
        if style == "photo" and len(history_times) != history_length:
            raise ValueError(
                f"Incomplete 0.4-second sensor history at {time_us} microseconds"
            )
        eye = d_view_eye(scene, 0, D_ELEVATION)
        filename = f"frame-{index:02d}.png"
        evidence = {}
        if style in ("road", "observed"):
            frame, labels = render(
                scene, 0, D_ELEVATION, eye_position=eye, style=style, return_evidence=True
            )
            # Publish the mask before its RGB frame so a streaming Fixer can never miss it.
            Image.fromarray(labels).save(output / "evidence" / filename)
            evidence = {
                "evidence": f"evidence/{filename}",
                "observed_photo_pixels": int(np.sum(labels == PHOTO)),
            }
            if style == "road":
                evidence["camera_road_pixels"] = int(np.sum(labels == ROAD_PHOTO))
        else:
            frame = render(scene, 0, D_ELEVATION, style=style, eye_position=eye)
        with NamedTemporaryFile(
            dir=output, suffix=".png", delete_on_close=False
        ) as tmp:
            frame.save(tmp, format="PNG", compress_level=2)
            tmp.close()
            Path(tmp.name).replace(output / filename)
        records.append(
            {
                "file": filename,
                "time_us": time_us,
                "history_us": history_times,
                "cameras": len(cameras),
                **evidence,
            }
        )
        print(f"{filename}  {time_us} us", flush=True)
    if len(records) != count:
        raise ValueError(f"Requested {count} frames, received {len(records)}")
    manifest = {
        "style": style,
        "dataset": dataset,
        "clip_id": clip_id,
        "first_spin": first_spin,
        "frames": records,
    }
    (output / "sensors.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("clip_id")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--first-spin", required=True, type=int, help="Zero-based LiDAR spin"
    )
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--dataset", choices=("pai", "pandaset"), default="pai")
    parser.add_argument("--style", choices=("road", "observed", "photo"), default="road",
                        help="Observed with camera road (default), depth-confirmed only, or appearance completion")
    args = parser.parse_args()
    render_sequence(
        args.directory,
        args.clip_id,
        args.output,
        args.first_spin,
        args.frames,
        args.dataset,
        args.style,
    )
