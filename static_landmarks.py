"""Triangulation and locally supported plane fits for static-scene reprojection."""

import numpy as np
from scipy.spatial import cKDTree


def triangulate_tracks(observations, poses, model, *, max_error_px=1.3):
    """Fix each landmark from three calibrated observations and check parallax.

    Observations have shape (3, tracks, 2). Returned track indices refer to the
    input array. Poses map camera coordinates to a common metric world frame.
    """
    if len(poses) != 3 or observations.shape[0] != 3:
        raise ValueError("Three camera poses and observations are required")
    indices = np.flatnonzero(np.isfinite(observations).all(axis=(0, 2)))
    if not len(indices):
        return indices, np.empty((0, 3))
    uv = observations[:, indices]
    origins = np.array([pose.translation for pose in poses])
    rays = np.stack(
        [
            pose.rotation.apply(model.pixel2ray(pixels))
            for pose, pixels in zip(poses, uv)
        ]
    )
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    # Least squares intersection of unit bearing rays in a local metric frame.
    projectors = np.eye(3) - rays[..., :, None] * rays[..., None, :]
    normal = projectors.sum(axis=0)
    offsets = origins - origins[0]
    rhs = np.einsum("knij,kj->ni", projectors, offsets)
    angular_span = np.linalg.norm(np.cross(rays[0], rays[-1]), axis=1)
    good = angular_span > 0.012
    points = np.zeros_like(rhs)
    points[good] = np.linalg.solve(normal[good], rhs[good, :, None])[..., 0]
    points += origins[0]
    for camera, pixels in zip(poses, uv):
        local = camera.inv().apply(points)
        with np.errstate(invalid="ignore", divide="ignore"):
            residual = np.linalg.norm(model.ray2pixel(local) - pixels, axis=1)
        good &= (local[:, 2] > 3) & (np.linalg.norm(local, axis=1) < 105)
        good &= residual <= max_error_px
    return indices[good], points[good]


def vertical_patches(points, *, resolution=0.23, tolerance=0.15, limit=8):
    """Extract bounded vertical LiDAR surfaces, balancing density with voxels."""
    _, idx = np.unique(
        np.floor(points / resolution).astype("i4"), axis=0, return_index=True
    )
    samples = points[idx]
    rng = np.random.default_rng(727)
    patches = []
    for _ in range(limit):
        if len(samples) < 35:
            break
        paired = samples[rng.integers(len(samples), size=(200, 2)), :2]
        direction = paired[:, 1] - paired[:, 0]
        length = np.linalg.norm(direction, axis=1)
        valid = length > 2
        if not valid.any():
            break
        direction = direction[valid] / length[valid, None]
        normals = np.column_stack([-direction[:, 1], direction[:, 0]])
        bias = np.sum(normals * paired[valid, 0], axis=1)
        distances = abs(samples[:, :2] @ normals.T - bias)
        winner = np.count_nonzero(distances < tolerance, axis=0).argmax()
        support = distances[:, winner] < tolerance
        if support.sum() < 35:
            break
        face = samples[support]
        samples = samples[~support]
        if np.ptp(face[:, 2]) < 1.1:
            continue
        centre = np.median(face[:, :2], axis=0)
        _, axes = np.linalg.eigh(np.cov((face[:, :2] - centre).T))
        normal, tangent = axes.T
        along = face[:, :2] @ tangent
        if np.ptp(along) < 3.5:
            continue
        support_tree = cKDTree(np.column_stack((along, face[:, 2])))
        patches.append((normal, np.median(face[:, :2] @ normal), tangent, support_tree))
    return patches


def intersect_walls(eye, rays, patches):
    """Intersect rays only near a measured portion of each fitted surface."""
    depth = np.full(rays.shape[:2], np.inf, dtype="f4")
    for normal, offset, tangent, tree in patches:
        denominator = rays[:, :, :2] @ normal
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (offset - eye[:2] @ normal) / denominator
        valid = (z > 4) & (z < 105) & (z < depth) & (abs(denominator) > 0.15)
        positions = eye + rays[valid] * z[valid, None]
        coords = np.column_stack((positions[:, :2] @ tangent, positions[:, 2]))
        nearest = tree.query(coords, distance_upper_bound=1.05)[0]
        depth[valid] = np.where(np.isfinite(nearest), z[valid], depth[valid])
    return depth


def sidewalk_patch(points, road_plane):
    """Fit the top of a raised pavement, restricted to its measured footprint."""
    a, b, c = road_plane
    height = points[:, 2] - points[:, :2] @ [a, b] - c
    use = (height > 0.065) & (height < 0.29)
    candidates = points[use]
    if len(candidates) < 35:
        return None
    # A pole or vehicle may cross this height band at a single location.
    _, idx = np.unique(
        np.floor(candidates[:, :2] / 0.25).astype("i4"), axis=0, return_index=True
    )
    sample = candidates[idx]
    if len(sample) < 25:
        return None
    A = np.column_stack((sample[:, :2], np.ones(len(sample))))
    coeff = np.array([a, b, c + np.median(sample[:, 2] - sample[:, :2] @ [a, b] - c)])
    for _ in range(3):
        fit = abs(A @ coeff - sample[:, 2]) < 0.05
        if fit.sum() < 20:
            return None
        coeff = np.linalg.lstsq(A[fit], sample[fit, 2], rcond=None)[0]
    if np.linalg.norm(coeff[:2] - road_plane[:2]) > 0.09:
        return None
    support = abs(A @ coeff - sample[:, 2]) < 0.05
    return coeff, cKDTree(sample[support, :2])
