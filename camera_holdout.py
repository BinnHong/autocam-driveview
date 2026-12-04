"""Evaluate PAI photo reprojection with an entire camera stream withheld."""

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from physical_ai_av.calibration import CameraIntrinsics, SensorExtrinsics
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter

from multiview import RoadHistory
from pai import Video, calibration, clip_packets, past_trajectory
from reality import _photo_layer, _photograph, _point_layer, project_photos, reconstruct


def target_grid(model):
    # Sample native 2x2 pixel blocks at their centres. Score the upper two
    # thirds, avoiding the recording vehicle's hood in the front-wide camera.
    width, height = model.width // 2, model.height // 3
    y, x = np.mgrid[:height, :width]
    native = np.stack((2 * x + 0.5, 2 * y + 0.5), axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rays = model.pixel2ray(native)
    rays[(native == model.principal_point).all(axis=2)] = [0, 0, 1]
    if not np.isfinite(rays).all() or np.min(rays[:, :, 2]) <= 0:
        raise ValueError("Holdout camera requires forward-facing calibrated rays")
    return rays / rays[:, :, 2:]


def target_view(model, local_rays, pose):
    def project(points):
        local = pose.inv().apply(points)
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = model.ray2pixel(local)
        uv[(local[:, :2] == 0).all(axis=1)] = model.principal_point
        return np.column_stack(((uv - 0.5) / 2, local[:, 2])).astype("f4")

    rays = local_rays @ pose.rotation.as_matrix().T
    return project, rays


def source_agreement(scene, photo, *, grazing=False):
    """Independently check target depth against LiDAR in each source camera."""
    eligible = np.flatnonzero(np.isfinite(photo.depth.ravel()))
    world = photo.world[eligible]
    weighted = np.zeros((len(world), 3), dtype="f4")
    mass = np.zeros(len(world), dtype="f4")
    ones = np.ones(len(world), dtype=bool)
    for camera, front in zip(scene.cameras, scene.visibility):
        if front is None or not len(world):
            continue
        ids, weight, color = _photograph(
            camera, front, world, ones, angle_power=4 if grazing else 10
        )
        use = weight > 0.015
        ids, weight, color = ids[use], weight[use], color[use]
        local = camera.camera_to_ego.inv().apply(world[ids])
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = camera.model.ray2pixel(local)
        uv[(local[:, :2] == 0).all(axis=1)] = camera.model.principal_point
        x, y = (uv / 12).astype(int).T
        surface = front[y, x]
        distance = np.linalg.norm(local, axis=1)
        agree = np.isfinite(surface) & (
            abs(surface - distance) <= 0.35 + 0.05 * distance
        )
        mass[ids[agree]] += weight[agree]
        weighted[ids[agree]] += weight[agree, None] * color[agree]
    use = mass > 0
    overlap = np.zeros(photo.weight.size, dtype=bool)
    overlap[eligible[use]] = True
    candidate = photo.rgb.copy().reshape(-1, 3)
    candidate[eligible[use]] = weighted[use] / mass[use, None]
    return overlap.reshape(photo.depth.shape), candidate.reshape(photo.rgb.shape)


def as_rgb(array):
    return np.rint(np.clip(array, 0, 255)).astype("u1")


def evidence_classes(photo, overlap):
    # 0: weak or absent photo, 1: photo with unconfirmed depth, 2/3:
    # corroborated source/target surface, away from / near depth transitions.
    valid = np.isfinite(photo.depth)
    near = minimum_filter(photo.depth, size=7)
    far = maximum_filter(np.where(valid, photo.depth, 0), size=7)
    edge = far > near * 1.10 + 0.45
    result = (photo.weight > 0.015).astype("u1")
    result[overlap] = 2
    result[overlap & edge] = 3
    return result


def predict(directory, clip, output, target, start, count, display_frame=None):
    model = CameraIntrinsics.from_intrinsics_df(
        calibration(directory, "camera_intrinsics", clip)
    ).camera_models[target]
    extrinsic = SensorExtrinsics.from_extrinsics_df(
        calibration(directory, "sensor_extrinsics", clip)
    ).sensor_poses[target]
    motion = pd.read_parquet(directory / f"{clip}.egomotion.parquet").sort_values(
        "timestamp"
    )
    stamps = pd.read_parquet(
        directory / f"{clip}.{target}.timestamps.parquet"
    ).timestamp.to_numpy()
    rays = target_grid(model)
    history = RoadHistory(max_scans=4)
    rows = []
    with TemporaryDirectory(prefix="holdout-sources-") as tmp:
        root = Path(tmp)
        for file in directory.iterdir():
            if file.is_file() and not file.name.startswith(f"{clip}.{target}."):
                (root / file.name).symlink_to(file.resolve())
        assert not (root / f"{clip}.{target}.mp4").exists()
        packets = clip_packets(root, clip)
        try:
            for spin_us, xyz, intensity, cameras, ego_pose in packets:
                if spin_us < start - 420_000:
                    continue
                assert all(camera.name != target for camera in cameras)
                scene = reconstruct(spin_us, xyz, intensity, cameras)
                history.attach(scene, ego_pose)
                if spin_us < start:
                    continue
                index = stamps.searchsorted(spin_us, side="right") - 1
                if (
                    index < 0
                    or spin_us - stamps[index] > 110_000
                    or len(scene.history) != 4
                ):
                    raise ValueError("Incomplete synchronized holdout window")
                past = [entry.timestamp_us for entry, _ in scene.history]
                exposure = int(stamps[index])
                trajectory = past_trajectory(motion, spin_us - 110_000, spin_us)
                pose = ego_pose.inv() * trajectory(np.array([exposure]))[0] * extrinsic
                project, ego_rays = target_view(model, rays, pose)
                photo = project_photos(scene, project, ego_rays, pose.translation)
                overlap, candidate = source_agreement(scene, photo)
                classes = evidence_classes(photo, overlap)
                # Test additional oblique colour only where the normal photo
                # evidence is weak, target geometry is supported, and a source
                # depth cell corroborates the projected surface.
                oblique, oblique_rgb = source_agreement(scene, photo, grazing=True)
                rescued = (classes == 0) & oblique
                rgb = as_rgb(photo.rgb)
                rgb[classes == 0] = [94, 94, 94]
                frame = len(rows)
                if frame == display_frame:
                    shape = photo.depth.shape[::-1]
                    colors, depths = _point_layer(
                        scene, project, shape, measured_only=False
                    )
                    display, _ = _photo_layer(
                        scene, project, ego_rays, pose.translation, colors, depths
                    )
                    Image.fromarray(display).save(output / f"display-{frame:03d}.png")
                np.savez_compressed(
                    output / f"{frame:03d}.npz",
                    rgb=rgb,
                    classes=classes,
                    candidate=as_rgb(candidate),
                    weight=photo.weight.astype("f4"),
                    raw=as_rgb(photo.rgb),
                    rescued=rescued,
                    oblique_rgb=as_rgb(oblique_rgb[rescued]),
                )
                rows.append(
                    (frame, spin_us, exposure, *past, "|".join(c.name for c in cameras))
                )
                print(
                    frame,
                    spin_us,
                    len(cameras),
                    "corroborated fraction",
                    round(overlap.mean(), 3),
                    flush=True,
                )
                if len(rows) == count:
                    break
        finally:
            packets.close()
    if len(rows) != count:
        raise ValueError(f"Requested {count} frames, received {len(rows)}")
    with (output / "windows.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "frame",
                "spin_us",
                "exposure_us",
                "past4",
                "past3",
                "past2",
                "past1",
                "sources",
            )
        )
        writer.writerows(rows)


def score(directory, clip, output, target):
    with (output / "windows.csv").open() as f:
        rows = list(csv.DictReader(f))
    timestamps = pd.read_parquet(
        directory / f"{clip}.{target}.timestamps.parquet"
    ).timestamp
    with ExitStack() as stack:
        video = Video(stack, directory / f"{clip}.{target}.mp4", timestamps)
        report = stack.enter_context((output / "metrics.csv").open("w", newline=""))
        writer = csv.writer(report)
        writer.writerow(
            (
                "frame",
                "region",
                "pixels",
                "rgb_abs_sum",
                "rgb_squared_sum",
                "filtered_abs_sum",
            )
        )
        for row in rows:
            frame = int(row["frame"])
            ts, native = video.at(int(row["spin_us"]))
            assert ts == int(row["exposure_us"])
            with np.load(output / f"{frame:03d}.npz") as result:
                image, classes, candidate = (
                    result["rgb"],
                    result["classes"],
                    result["candidate"],
                )
            h, w = classes.shape
            ref = (
                Image.fromarray(native)
                .crop((0, 0, 2 * w, 2 * h))
                .resize((w, h), Image.Resampling.BOX)
            )
            ref.save(output / f"reference-{frame:03d}.png")
            rgb = np.asarray(ref).astype("i2")
            delta = image.astype("i2") - rgb
            for key, area in (
                ("corroborated", classes >= 2),
                ("interior", classes == 2),
                ("boundary", classes == 3),
                ("unconfirmed", classes == 1),
                ("missing", classes == 0),
            ):
                pixels = int(area.sum())
                if key == "missing":
                    writer.writerow((frame, key, pixels, "", "", ""))
                    continue
                e = delta[area].astype("i4")
                filtered_error = abs(candidate[area].astype("i2") - rgb[area]).sum()
                writer.writerow(
                    (
                        frame,
                        key,
                        pixels,
                        int(abs(e).sum()),
                        int((e * e).sum()),
                        int(filtered_error),
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Extracted PAI clip directory")
    parser.add_argument("clip", help="PAI clip ID")
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", default="camera_front_wide_120fov")
    parser.add_argument("--start-us", type=int, required=True)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument(
        "--display-frame",
        type=int,
        help="Also run the standard photo completion on this zero-based frame",
    )
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if args.display_frame is not None and not 0 <= args.display_frame < args.frames:
        parser.error("--display-frame must be inside the requested window")
    args.output.mkdir(parents=True, exist_ok=True)
    predict(
        args.directory,
        args.clip,
        args.output,
        args.target,
        args.start_us,
        args.frames,
        args.display_frame,
    )
    score(args.directory, args.clip, args.output, args.target)
