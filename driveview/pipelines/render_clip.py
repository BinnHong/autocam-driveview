"""Render a sequence of calibrated LiDAR scans from the forward-facing elevated D view."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from driveview.rendering.evidence import NEAR_COMPLETED, PHOTO, ROAD_PHOTO
from driveview.rendering.multiview import RoadHistory
from driveview.datasets.pai import clip_packets
from driveview.perception.tracking import Perception
from driveview.rendering.reality import DEFAULT_NEAR_RADIUS, D_ELEVATION, d_view_eye, reconstruct, render


def render_sequence(
    directory, clip_id, output, first_spin, count, dataset="pai", style="hybrid", near_radius=DEFAULT_NEAR_RADIUS,
):
    history_length = 4
    if first_spin < 0 or count < 1:
        raise ValueError("Provide a nonnegative first spin and at least one output frame")
    if style not in ("hybrid", "road", "observed", "photo"):
        raise ValueError("Choose hybrid, road, observed or photo")
    if style == "photo" and first_spin < history_length:
        raise ValueError("The completed photo sequence requires four earlier spins")
    if style == "hybrid" and (not np.isfinite(near_radius) or near_radius <= 0):
        raise ValueError("Near radius must be positive and finite")
    warmup = min(first_spin, history_length)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Use an empty output directory: {output}")
    if style in ("hybrid", "road", "observed"):
        (output / "evidence").mkdir()
    if style == "hybrid":
        (output / "completion").mkdir()
    history = RoadHistory(history_length)
    perception = Perception() if style in ("hybrid", "photo") else None
    records = []
    reader = clip_packets
    if dataset == "pandaset":
        from driveview.datasets.pandaset import packets as reader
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
        if style in ("hybrid", "road", "observed"):
            layers = render(
                scene, 0, D_ELEVATION, eye_position=eye, style=style, near_radius=near_radius,
                return_evidence=True, return_completion=(style == "hybrid"),
            )
            frame, labels = layers[:2]
            metadata = PngInfo()
            if style == "hybrid":
                metadata.add_text("render_style", style)
                layers[2].save(output / "completion" / filename, compress_level=2)
            # Publish context and mask before making the RGB frame visible to workers.
            Image.fromarray(labels).save(output / "evidence" / filename, pnginfo=metadata)
            evidence = {
                "evidence": f"evidence/{filename}",
                "observed_photo_pixels": int(np.sum(labels == PHOTO)),
            }
            if style == "hybrid":
                evidence["near_completed_pixels"] = int(np.sum(labels == NEAR_COMPLETED))
            if style in ("hybrid", "road"):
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
    if style == "hybrid":
        manifest["near_radius_m"] = near_radius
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
    parser.add_argument("--style", choices=("hybrid", "road", "observed", "photo"), default="hybrid",
                        help="Completed near field with observed far field (default), road, observed, or photo")
    parser.add_argument("--near-radius", type=float, default=DEFAULT_NEAR_RADIUS, help="Hybrid radius from ego center in metres")
    args = parser.parse_args()
    render_sequence(
        args.directory,
        args.clip_id,
        args.output,
        args.first_spin,
        args.frames,
        args.dataset,
        args.style,
        args.near_radius,
    )
