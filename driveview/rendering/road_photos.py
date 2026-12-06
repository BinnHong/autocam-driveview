"""Photographic infill on the fitted local road, with independent source and target gates."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from driveview.rendering.reality import VISIBILITY_CELL, _photograph

@dataclass
class RoadPixels:
    allowed: np.ndarray
    measured: np.ndarray
    reference: np.ndarray

    def accepts(self, x, y, colors):
        row, col = y // VISIBILITY_CELL, x // VISIBILITY_CELL
        # In unmeasured source cells the photograph must also resemble an adjacent
        # measured road patch. Direct samples preserve paint and shadow boundaries.
        similar = np.max(abs(colors - self.reference[row, col]), axis=1) <= 42
        return self.allowed[row, col] & (self.measured[row, col] | similar)


def source_road(camera, visibility, plane):
    """Find source-image cells on the measured road and reject obstacle edges."""
    if visibility is None:
        return None
    h, w = camera.image.shape[:2]
    yy, xx = np.indices(visibility.shape)
    x = np.minimum(xx * VISIBILITY_CELL + VISIBILITY_CELL // 2, w - 1)
    y = np.minimum(yy * VISIBILITY_CELL + VISIBILITY_CELL // 2, h - 1)
    valid = np.isfinite(visibility)
    uv = np.column_stack((x[valid], y[valid]))
    if not len(uv):
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        direction = camera.model.pixel2ray(uv)
    if hasattr(camera.model, "principal_point"):
        direction[(uv == camera.model.principal_point).all(axis=1)] = [0, 0, 1]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    xyz = camera.camera_to_ego.apply(direction * visibility[valid, None])
    dz = xyz[:, 2] - xyz[:, :2] @ plane[:2] - plane[2]
    road = np.zeros_like(valid)
    road[valid] = (abs(dz) <= 0.13) & (np.linalg.norm(xyz[:, :2], axis=1) < 30)
    if not road.any():
        return None
    obstacle = np.zeros_like(valid)
    obstacle[valid] = ~np.isfinite(dz) | (dz > 0.18) | (dz < -0.20)
    gap, nearest = distance_transform_edt(~road, return_indices=True)
    allowed = (road | ~valid) & (gap <= 5) & ~maximum_filter(obstacle, size=3)
    colors = camera.image[y, x]
    return RoadPixels(allowed, road, colors[tuple(nearest)])


def road_cameras(cameras, visibility, plane):
    sources = []
    for camera, front in zip(cameras, visibility):
        support = source_road(camera, front, plane)
        if support is not None:
            sources.append((camera, front, support))
    return tuple(sources)


def sample_road(cameras, positions, candidates, total, rgb, mask):
    for camera, visibility, support in cameras:
        i, weight, color = _photograph(camera, visibility, positions, None, road_support=support)
        ids = candidates[i]
        use = (weight > 0.035) & (weight > total[ids])
        ids = ids[use]
        total[ids] = weight[use]
        rgb[ids] = color[use] * weight[use, None]
        mask.ravel()[ids] = True


def add_camera_road(scene, surfaces, world, depth, ground, distance, total, rgb):
    """Fill only unsupported road pixels. Return their label mask in the target view."""
    mask = np.zeros(depth.shape, dtype=bool)
    if scene.plane is None or not len(surfaces):
        return mask
    height = surfaces[:, 2] - surfaces[:, :2] @ scene.plane[:2] - scene.plane[2]
    road = surfaces[abs(height) <= 0.13, :2]
    if not len(road):
        return mask
    # A fitted plane may pass through a wall, curb, or an unseen part of a hill.
    # Bound its footprint by real nearby road returns and stop at foreground depth.
    finite = np.isfinite(ground)
    near = minimum_filter(depth, size=9)
    close_depth = near + 0.30 + 0.018 * distance >= distance
    on_ground = np.zeros_like(finite)
    on_ground[finite] = abs(distance[finite] - ground[finite]) <= 0.20
    on_ground &= np.isfinite(depth) | (distance == ground)
    candidates = np.flatnonzero(
        on_ground & close_depth & (total.reshape(depth.shape) <= 0.015)
        & (np.abs(world[:, 1]).reshape(depth.shape) <= 7.0)
        & (np.abs(world[:, 0]).reshape(depth.shape) <= 27.0)
    )
    if not len(candidates):
        return mask
    tree = cKDTree(road)
    gap, _ = tree.query(world[candidates, :2], distance_upper_bound=1.75)
    candidates = candidates[np.isfinite(gap)]
    obstacles = surfaces[(height > 0.15) & (height < 3.5), :2]
    if len(obstacles) and len(candidates):
        gap, _ = cKDTree(obstacles).query(world[candidates, :2], distance_upper_bound=0.50)
        candidates = candidates[~np.isfinite(gap)]
    if not len(candidates):
        return mask
    cameras = road_cameras(scene.cameras, scene.visibility, scene.plane)
    sample_road(cameras, world[candidates], candidates, total, rgb, mask)
    # Keep the freshest usable photograph. For past exposures also require a
    # local road return in that scan near the pose-aligned sampling position.
    for entry, old_from_current in reversed(scene.history):
        candidates = candidates[~mask.ravel()[candidates]]
        if not len(candidates):
            break
        local = old_from_current.apply(world[candidates])
        gap, _ = entry.surface.query(local * [1., 1., 2.5], distance_upper_bound=0.85)
        usable = np.isfinite(gap)
        if usable.any():
            sample_road(entry.road_cameras, local[usable], candidates[usable], total, rgb, mask)
    return mask
