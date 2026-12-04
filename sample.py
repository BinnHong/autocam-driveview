"""Fetch the public KITTI smoke-test input and reconstruct it on request."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.spatial.transform import RigidTransform

from reality import Camera, reconstruct

BASE = "https://raw.githubusercontent.com/open-mmlab/mmdetection3d/fe25f7a51d36e3702f961e198894580d83c4387b/demo/data/kitti/"
FILES = {
    "000008.bin": "3b9de6cc966534900f6a1bdc93b21772e47a334eb2ef18082021956520d902d1",
    "000008.png": "5b988d2a04d51850610b38ce50a66fd4027f3f5e645e5f2198d0522f4cf9a640",
}
DATA = Path(__file__).resolve().parent / ".sample"


def fetch():
    DATA.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        target = DATA / name
        if (
            target.exists()
            and hashlib.sha256(target.read_bytes()).hexdigest() == digest
        ):
            continue
        with urlopen(BASE + name, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        with NamedTemporaryFile(dir=DATA, delete=False) as temp:
            temp.write(data)
        Path(temp.name).replace(target)


class Pinhole:
    def __init__(self, width, height, matrix):
        self.width, self.height = width, height
        self.matrix = np.asarray(matrix, dtype=float)
        self.inverse = np.linalg.inv(self.matrix)

    def ray2pixel(self, xyz):
        p = xyz @ self.matrix.T
        return p[:, :2] / p[:, 2, None]

    def pixel2ray(self, uv):
        rays = np.column_stack([uv, np.ones(len(uv))]) @ self.inverse.T
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def sample():
    scan = np.fromfile(DATA / "000008.bin", dtype="<f4").reshape(-1, 4)
    rgb = np.array(Image.open(DATA / "000008.png").convert("RGB"))
    # CAM2 projection and rectified lidar2cam from this sample's 000008.pkl.
    k = np.array([[721.5377, 0, 609.5593], [0, 721.5377, 172.854], [0, 0, 1]])
    camera_from_lidar = np.array(
        [
            [0.000234774, -0.99994415, -0.010563477, -0.002796817],
            [0.010449408, 0.010565354, -0.999889612, -0.075108789],
            [0.999945402, 0.000124365, 0.010451303, -0.272132784],
            [0, 0, 0, 1],
        ]
    )
    camera_from_lidar[:3, 3] += np.linalg.solve(k, [44.85728, 0.2163791, 0.002745884])
    ego_from_lidar = RigidTransform.from_translation([0.0, 0.0, 1.73])
    camera = Camera(
        rgb,
        Pinhole(rgb.shape[1], rgb.shape[0], k),
        ego_from_lidar * RigidTransform.from_matrix(camera_from_lidar).inv(),
    )
    return reconstruct(
        0, ego_from_lidar.apply(scan[:, :3]), (scan[:, 3] * 255).astype("u1"), [camera]
    )


if __name__ == "__main__":
    fetch()
    frame = sample()
    print(f"KITTI 000008: {frame.returns} returns, {frame.textured} camera-colored")
