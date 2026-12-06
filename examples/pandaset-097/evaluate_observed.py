"""Score sensor coverage on the released drive and RGB against a withheld front camera."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from driveview.pipelines.camera_holdout import as_rgb, target_grid, target_view
from driveview.rendering.evidence import EGO, MATTE, NEAR_COMPLETED, UNKNOWN
from driveview.enhancement.fixer_video import source_frames
from driveview.rendering.multiview import RoadHistory
from driveview.datasets.pandaset import packets
from driveview.rendering.reality import project_photos, reconstruct


def sequence_metrics(folder):
    counts = np.zeros(NEAR_COMPLETED + 1, dtype=np.int64)
    changes = eligible = 0
    previous = None
    for path in source_frames(folder):
        with Image.open(folder / "evidence" / path.name) as mask, Image.open(path) as rgb:
            labels = np.asarray(mask)
            matte = 0 if mask.info.get("render_style") == "hybrid" else MATTE
            if not np.all(np.asarray(rgb)[labels == UNKNOWN] == matte):
                raise ValueError(f"Unexpected colour in unknown region of {path.name}")
        counts += np.bincount(labels.ravel(), minlength=len(counts))
        if previous is not None:
            comparable = (labels != EGO) & (previous != EGO)
            changes += np.count_nonzero(((labels == UNKNOWN) != (previous == UNKNOWN)) & comparable)
            eligible += np.count_nonzero(comparable)
        previous = labels
    print("D-view pixel shares (unknown / depth-confirmed photo / ego / intensity / camera road / near completion)", 100 * counts / counts.sum())
    if eligible:
        print("Adjacent known/unknown changes excluding ego (%)", 100 * changes / eligible)


def holdout(directory):
    totals = Counter()
    for spin in (30, 55, 79):
        history = RoadHistory(4)
        for time, xyz, intensity, cameras, pose in packets(
            directory, "097", first_spin=spin - 4, stop_spin=spin + 1
        ):
            front = next(c for c in cameras if c.name == "front_camera")
            sources = tuple(c for c in cameras if c.name != front.name)
            scene = reconstruct(time, xyz, intensity, sources)
            history.attach(scene, pose)
        rays = target_grid(front.model)
        project, rays = target_view(front.model, rays, front.camera_to_ego)
        height, width = rays.shape[:2]
        ref = Image.fromarray(front.image).crop((0, 0, width * 2, height * 2))
        ref = np.asarray(ref.resize((width, height), Image.Resampling.BOX), dtype="i2")
        args = (scene, project, rays, front.camera_to_ego.translation)
        observed = project_photos(*args, observed=True, camera_road=True)
        legacy = project_photos(*args)
        mask = observed.weight > 0.015
        road = observed.road_photo
        totals["road_count"] += np.count_nonzero(road)
        totals["road_error"] += int(np.abs(as_rgb(observed.rgb)[road].astype("i2") - ref[road]).sum())
        totals["pixels"] += mask.size
        totals["accepted"] += np.count_nonzero(mask)
        for label, photo in (("observed", observed), ("legacy", legacy)):
            error = np.abs(as_rgb(photo.rgb)[mask].astype("i2") - ref[mask])
            totals[label] += int(error.sum())
    print("Withheld front camera coverage (%)", 100 * totals["accepted"] / totals["pixels"])
    if totals["road_count"]:
        print("Extra camera road pixels / assessed pixels", totals["road_count"], totals["pixels"])
        print("Extra road-only RGB MAE", totals["road_error"] / (3 * totals["road_count"]))
    for label in ("observed", "legacy"):
        print(label, "source RGB MAE on the same accepted pixels", totals[label] / (3 * totals["accepted"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("render", type=Path, nargs="?", help="Also check the D-view PNGs and masks")
    args = parser.parse_args()
    if args.render:
        sequence_metrics(args.render)
    holdout(args.data)
