"""Read the six synchronized cameras and world-coordinate returns of the PandaSet demo."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.transform import RigidTransform, Rotation

from driveview.datasets.calibration import Pinhole
from driveview.paths import REPO_ROOT
from driveview.rendering.reality import Camera

CAMERAS = (
    "front_camera",
    "front_left_camera",
    "front_right_camera",
    "left_camera",
    "right_camera",
    "back_camera",
)
DEMO = REPO_ROOT / "examples" / "pandaset-097"
# PandaSet's local x points right and y forward. In this renderer x points forward and y left.
RIG_FROM_EGO = RigidTransform.from_rotation(Rotation.from_euler("z", 90, degrees=True))


def load_json(path):
    return json.loads(path.read_text())


def pose(record):
    rotation = Rotation.from_quat([record["heading"][k] for k in "xyzw"])
    translation = [record["position"][k] for k in "xyz"]
    return RigidTransform.from_components(rotation=rotation, translation=translation)


def packets(directory, clip_id, *, first_spin, stop_spin):
    if clip_id != "097":
        raise ValueError("The published PandaSet input manifest is for sequence 097")
    directory = Path(directory)
    digests = load_json(DEMO / "inputs.json")
    lidar = directory / "lidar"
    poses = load_json(lidar / "poses.json")
    times = load_json(lidar / "timestamps.json")
    calibration = {}
    for name in CAMERAS:
        folder = directory / "camera" / name
        intrinsics = load_json(folder / "intrinsics.json")
        matrix = [
            [intrinsics["fx"], 0, intrinsics["cx"]],
            [0, intrinsics["fy"], intrinsics["cy"]],
            [0, 0, 1],
        ]
        calibration[name] = (
            folder,
            np.asarray(load_json(folder / "timestamps.json")),
            load_json(folder / "poses.json"),
            matrix,
        )
    for index in range(first_spin, stop_spin):
        filename = f"{index:02d}.pkl.gz"
        key = f"lidar/{filename}"
        if key not in digests:
            raise ValueError(
                f"Spin {index} is outside the verified PandaSet demo segment"
            )
        packed = (lidar / filename).read_bytes()
        if hashlib.sha256(packed).hexdigest() != digests[key]:
            raise ValueError(f"PandaSet input checksum mismatch: {filename}")
        # Only deserialize the exact published example bytes verified above.
        raw = pd.read_pickle(BytesIO(packed), compression="gzip")
        timestamp = times[index]
        current = raw[(raw.t <= timestamp) & (raw.t > timestamp - 0.1)]
        world_from_ego = pose(poses[index]) * RIG_FROM_EGO
        ego_from_world = world_from_ego.inv()
        xyz = ego_from_world.apply(current[["x", "y", "z"]].to_numpy())
        intensity = np.clip(current.i.to_numpy(), 0, 255).astype("uint8")
        cameras = []
        for name, (folder, exposure_times, camera_poses, matrix) in calibration.items():
            sample = int(exposure_times.searchsorted(timestamp, side="right")) - 1
            if sample < 0 or timestamp - exposure_times[sample] > 0.11:
                raise ValueError(f"No recent {name} exposure for spin {index}")
            with Image.open(folder / f"{sample:02d}.jpg") as im:
                model = Pinhole(im.width, im.height, matrix)
                rgb = np.array(im.convert("RGB"))
            cameras.append(
                Camera(rgb, model, ego_from_world * pose(camera_poses[sample]), name)
            )
        yield round(timestamp * 1_000_000), xyz, intensity, cameras, world_from_ego
