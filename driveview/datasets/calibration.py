"""Pinhole projection for rectified camera images."""

import numpy as np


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
