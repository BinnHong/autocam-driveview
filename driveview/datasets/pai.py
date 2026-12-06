"""NVIDIA Physical AI AV adapter for extracted clip members, no Hub access needed."""

from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import av
import DracoPy
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from physical_ai_av.calibration import CameraIntrinsics, SensorExtrinsics
from scipy.spatial.transform import RigidTransform, Rotation, Slerp

from driveview.rendering.multiview import RoadHistory
from driveview.rendering.reality import Camera, reconstruct


class Video:
    def __init__(self, stack, path, timestamps):
        self.container = stack.enter_context(av.open(str(path)))
        self.frames = iter(self.container.decode(video=0))
        self.times = np.asarray(timestamps, dtype="i8")
        if np.any(np.diff(self.times) <= 0):
            raise ValueError(f"Non-monotonic video timestamps: {path}")
        self.index = -1
        self.image = None

    def at(self, target):
        index = self.times.searchsorted(target, side="right") - 1
        if index < 0 or target - self.times[index] > 110_000:
            return None
        while self.index < index:
            frame = next(self.frames, None)
            if frame is None:
                raise ValueError("Camera video ended before its timestamp table")
            self.index += 1
            if self.index == index:
                self.image = frame.to_ndarray(format="rgb24")
        return int(self.times[index]), self.image


def decode_spin(blob, reference=None):
    cloud = DracoPy.decode(bytes(blob))
    timestamp = cloud.get_attribute_by_name("timestamp")
    intensity = cloud.get_attribute_by_name("intensity")
    if timestamp is not None and intensity is not None:
        return (
            cloud.points,
            intensity["data"].reshape(-1).astype("u1", copy=False),
            timestamp["data"].reshape(-1).astype("i8"),
        )
    if reference is None or cloud.colors is None or cloud.colors.shape[1] < 3:
        raise ValueError("PAI spin requires point times and intensities")
    intensity, low, high = cloud.colors[:, :3].astype(np.int64).T
    ticks = (high << 8) | low
    times = reference + np.rint(ticks * (210000 / 65535) - 105000).astype("i8")
    return cloud.points, intensity.astype("u1"), times


def calibration(directory, feature, clip):
    table = pd.read_parquet(directory / f"{feature}.parquet")
    return table.loc[clip] if "clip_id" in table.index.names else table


def past_trajectory(motion, start, end):
    # Only pose messages available by scan completion may affect this output.
    times = motion.timestamp.to_numpy()
    lo = max(0, times.searchsorted(start) - 1)
    window = motion.iloc[lo : times.searchsorted(end, side="right")]
    knots = window.timestamp.to_numpy()
    rotations = Rotation.from_quat(window[["qx", "qy", "qz", "qw"]].to_numpy(copy=True))
    positions = window[["x", "y", "z"]].to_numpy()
    spin = Slerp(knots - knots[0], rotations) if len(knots) > 1 else None

    def pose(query):
        query = np.clip(query, knots[0], knots[-1])
        translation = np.column_stack(
            [np.interp(query, knots, axis) for axis in positions.T]
        )
        rotation = (
            spin(query - knots[0])
            if spin
            else rotations[np.zeros(len(query), dtype=int)]
        )
        return RigidTransform.from_components(
            rotation=rotation, translation=translation
        )

    return pose


def clip_packets(directory, clip, *, first_spin=0, stop_spin=None):
    """Yield immediately after processing each completed spin. Keep one spin in memory."""
    directory = Path(directory)
    lidar = "lidar_top_360fov"
    intrinsics = CameraIntrinsics.from_intrinsics_df(
        calibration(directory, "camera_intrinsics", clip)
    )
    poses = SensorExtrinsics.from_extrinsics_df(
        calibration(directory, "sensor_extrinsics", clip)
    ).sensor_poses
    motion = pd.read_parquet(directory / f"{clip}.egomotion.parquet").sort_values(
        "timestamp"
    )
    with ExitStack() as stack:
        videos = {}
        for name in intrinsics.camera_models:
            path = directory / f"{clip}.{name}.mp4"
            if path.exists():
                times = pd.read_parquet(
                    directory / f"{clip}.{name}.timestamps.parquet"
                ).timestamp
                videos[name] = Video(stack, path, times)
        if not videos:
            raise ValueError("No camera video matching the clip ID and calibration")
        reader = pq.ParquetFile(directory / f"{clip}.{lidar}.parquet")
        stack.callback(reader.close)
        columns = ["draco_encoded_pointcloud"]
        if "reference_timestamp" in reader.schema_arrow.names:
            columns.append("reference_timestamp")
        batches = reader.iter_batches(batch_size=1, columns=columns)
        for batch in islice(batches, first_spin, stop_spin):
            row = batch.to_pylist()[0]
            xyz, intensity, times = decode_spin(
                row["draco_encoded_pointcloud"], row.get("reference_timestamp")
            )
            valid = (times >= motion.timestamp.iloc[0]) & (
                times <= motion.timestamp.iloc[-1]
            )
            if not valid.any():
                continue
            times, xyz, intensity = times[valid], xyz[valid], intensity[valid]
            end = int(times.max())
            trajectory = past_trajectory(
                motion, min(int(times.min()), end - 110_000), end
            )
            ego_from_anchor = trajectory(np.array([end]))[0].inv()
            # Group equal time codes before interpolating the vehicle trajectory.
            unique, inverse = np.unique(times, return_inverse=True)
            sampled_poses = trajectory(unique)
            points = ego_from_anchor.apply(
                sampled_poses[inverse].apply(poses[lidar].apply(xyz))
            )
            cameras = []
            for name, video in videos.items():
                sample = video.at(end)
                if sample is None:
                    continue
                time, rgb = sample
                if time < motion.timestamp.iloc[0]:
                    continue
                pose = ego_from_anchor * trajectory(np.array([time]))[0] * poses[name]
                cameras.append(Camera(rgb, intrinsics.camera_models[name], pose, name))
            yield end, points, intensity, cameras, ego_from_anchor.inv()


def clip_frames(directory, clip, perception=None, *, history_scans=4):
    history = RoadHistory(history_scans)
    for end, points, intensity, cameras, pose in clip_packets(directory, clip):
        frame = reconstruct(end, points, intensity, cameras)
        if perception is not None:
            frame.driving = perception.update(end, points, cameras, pose, frame.plane)
        history.attach(frame, pose)
        yield frame


def download_clip(directory, clip, cameras):
    """Stage selected official clip members from an authorized HF dataset account."""
    import filecmp
    import os
    import shutil
    from tempfile import NamedTemporaryFile

    from physical_ai_av import PhysicalAIAVDatasetInterface

    avdi = PhysicalAIAVDatasetInterface()
    directory.mkdir(parents=True, exist_ok=True)
    for feature in [
        "sensor_extrinsics",
        "camera_intrinsics",
        "egomotion",
        "lidar_top_360fov",
        *cameras,
    ]:
        members = ("video", "frame_timestamps") if feature in cameras else None
        paths = avdi.get_clip_feature_paths(clip, feature, members=members, maybe_stream=True)
        for alias, source in paths.items():
            if feature in ("sensor_extrinsics", "camera_intrinsics"):
                name = feature + ".parquet"
            elif feature in cameras:
                name = f"{clip}.{feature}." + (
                    "mp4" if alias == "video" else "timestamps.parquet"
                )
            else:
                name = f"{clip}.{feature}.parquet"
            target = directory / name
            if target.exists():
                if filecmp.cmp(target, source, shallow=False):
                    continue
                raise FileExistsError(target)
            with NamedTemporaryFile(dir=directory, delete_on_close=False) as temp:
                with open(source, "rb") as src:
                    shutil.copyfileobj(src, temp)
                temp.close()
                os.link(temp.name, target)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=download_clip.__doc__)
    parser.add_argument("clip")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cameras", nargs="+", default=["camera_front_wide_120fov"])
    args = parser.parse_args()
    download_clip(args.directory, args.clip, args.cameras)
