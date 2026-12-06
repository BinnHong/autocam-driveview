"""Build a two-spin camera and LiDAR recording for the PAI adapter tests."""

import av
import DracoPy
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


def write_fixture(path):
    clip, camera, lidar = "test", "camera_front_wide_120fov", "lidar_top_360fov"
    camera_rotation = Rotation.from_matrix(
        [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    ).as_quat()
    cols = ["qx", "qy", "qz", "qw", "x", "y", "z"]
    poses = pd.DataFrame(
        [list(camera_rotation) + [0, 0, 0], [0, 0, 0, 1, 0, 0, 0]],
        index=[camera, lidar],
        columns=cols,
    )

    def calibration(df, name):
        pd.concat({clip: df}, names=["clip_id", "sensor_name"]).to_parquet(
            path / f"{name}.parquet"
        )

    calibration(poses, "sensor_extrinsics")
    params = {"cx": 32.0, "cy": 24.0, "width": 64, "height": 48}
    for i in range(5):
        params[f"fw_poly_{i}"] = 34.0 if i == 1 else 0.0
        params[f"bw_poly_{i}"] = 1 / 34 if i == 1 else 0.0
    calibration(pd.DataFrame([params], index=[camera]), "camera_intrinsics")
    motion = pd.DataFrame(
        {
            "timestamp": [0, 100000, 200000, 300000],
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
            "qw": 1.0,
            "x": [0.0, 1.0, 2.0, 3.0],
            "y": 0.0,
            "z": 0.0,
        }
    )
    motion.to_parquet(path / f"{clip}.egomotion.parquet")
    with av.open(str(path / f"{clip}.{camera}.mp4"), mode="w") as video:
        stream = video.add_stream("mpeg4", rate=10)
        stream.width, stream.height = 64, 48
        for rgb in ([240, 30, 10], [10, 40, 240]):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), rgb, dtype="u1"), format="rgb24"
            )
            for pkt in stream.encode(frame):
                video.mux(pkt)
        for pkt in stream.encode():
            video.mux(pkt)
    pd.DataFrame({"timestamp": [100000, 200000]}).to_parquet(
        path / f"{clip}.{camera}.timestamps.parquet"
    )
    y, z = np.meshgrid(np.linspace(-2, 2, 20), np.linspace(-1, 1, 15))
    xyz = np.column_stack([np.full(y.size, 9.0), y.ravel(), z.ravel()])
    colors = np.full((len(xyz), 3), [170, 0, 128], dtype="u1")
    blob = DracoPy.encode(xyz, colors=colors)
    pd.DataFrame(
        {
            "reference_timestamp": [100000, 200000],
            "draco_encoded_pointcloud": [blob, blob],
        }
    ).to_parquet(path / f"{clip}.{lidar}.parquet")
    return motion
