"""Render a matched set of near chase photographs from one PAI scan."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from driveview.datasets.pai import clip_frames
from driveview.rendering.reality import render


def camera_position(scene, height, yaw):
    # The view orbits the car centre, maintaining a 3.60 m rear bumper clearance at 0°.
    rad = np.deg2rad(yaw)
    x, y = 1.26 - 5.90 * np.cos(rad), -5.90 * np.sin(rad)
    a, b, c = scene.plane if scene.plane is not None else (0, 0, 0)
    return (x, y, a * x + b * y + c + height)


def presets():
    for history in (0, 2, 4):
        for row, height in zip("ABC", (1.85, 2.20, 2.55), strict=True):
            for column, pitch in enumerate((8, 12, 16), 1):
                yield f"{row}{column}-H{history}", height, pitch, 0, history
        for label, yaw in (("L", -4), ("R", 4)):
            yield f"B2{label}-H{history}", 2.20, 12, yaw, history


def render_set(scene, output):
    if len(scene.history) < 4:
        raise ValueError("The selected scan needs four recent prior observations")
    output.mkdir(exist_ok=True, parents=True)
    with (output / "presets.csv").open("w", newline="", encoding="utf-8") as file:
        table = csv.writer(file)
        table.writerow(
            (
                "preset",
                "timestamp_us",
                "height_above_road_m",
                "pitch_down_deg",
                "yaw_deg",
                "past_scans",
                "past_timestamps_us",
                "eye_x",
                "eye_y",
                "eye_z",
            )
        )
        for name, height, pitch, yaw, count in presets():
            history = scene.history[-count:] if count else ()
            frame = replace(scene, history=history)
            eye = camera_position(frame, height, yaw)
            render(frame, yaw, pitch, style="photo", eye_position=eye).save(output / f"{name}.png")
            timestamps = " ".join(str(e.timestamp_us) for e, _ in history)
            table.writerow(
                (name, frame.timestamp_us, height, pitch, yaw, count, timestamps, *eye)
            )
            print(name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("clip")
    parser.add_argument("timestamp_us", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for candidate in clip_frames(args.data, args.clip):
        if candidate.timestamp_us >= args.timestamp_us:
            render_set(candidate, args.output)
            break
    else:
        parser.error("Timestamp is past the end of the clip")
