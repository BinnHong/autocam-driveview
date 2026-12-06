"""Short-lived road observations for causal PAI novel views."""

from collections import deque
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree


@dataclass
class RoadObservation:
    timestamp_us: int
    pose: object
    cameras: tuple
    visibility: tuple
    confirmed_visibility: tuple
    surface: cKDTree
    raw_visibility: tuple
    plane: np.ndarray
    vehicle_points: dict = field(default_factory=dict)

    @cached_property
    def road_cameras(self):
        from driveview.rendering.road_photos import road_cameras

        return road_cameras(self.cameras, self.raw_visibility, self.plane)


class RoadHistory:
    def __init__(self, max_scans=4):
        self.frames = deque(maxlen=max_scans)
        # PAI spins at 10 Hz. Allow 20 ms of timestamp jitter at the oldest spin.
        self.max_age_us = max_scans * 100_000 + 20_000

    def attach(self, frame, pose):
        # Retain raw observations only. A rendered scene can outlive the iterator.
        if self.frames and frame.timestamp_us <= self.frames[-1].timestamp_us:
            self.frames.clear()
        while (
            self.frames and frame.timestamp_us - self.frames[0].timestamp_us > self.max_age_us
        ):
            self.frames.popleft()
        frame.history = tuple((entry, entry.pose.inv() * pose) for entry in self.frames)
        if frame.plane is None or not frame.cameras:
            return
        from driveview.rendering.vehicle_surfaces import observed_vehicle_points

        frame.vehicle_points = observed_vehicle_points(frame)
        points = frame.xyz[: frame.returns]
        dz = points[:, 2] - points[:, :2] @ frame.plane[:2] - frame.plane[2]
        road = points[
            (abs(points[:, :2]) < 28).all(axis=1) & (dz > -0.16) & (dz < 0.23)
        ]
        if not len(road) and not frame.vehicle_points:
            return
        # Increasing vertical distance in this metric rejects road/curb mismatches.
        tree = cKDTree(road * [1.0, 1.0, 2.5])
        nearest = tuple(
            None if d is None else minimum_filter(d, size=3) for d in frame.visibility
        )
        # A neighbouring return may veto a road sample at an occlusion edge.
        # Only the actual source cell can supply its depth.
        confirmed = tuple(
            None if raw is None else np.where(front + 0.35 + 0.05 * front >= raw, raw, np.inf)
            for raw, front in zip(frame.visibility, nearest)
        )
        self.frames.append(
            RoadObservation(
                frame.timestamp_us, pose, frame.cameras, nearest, confirmed, tree,
                frame.visibility, frame.plane, frame.vehicle_points,
            )
        )


def add_road_photographs(scene, positions, distance, ground, total, rgb, *, eligible_road=None):
    """Add supported past RGB to the current weighted sums before visual completion."""
    from driveview.rendering.reality import _photograph

    plane = scene.plane
    dz = positions[:, 2] - positions[:, :2] @ plane[:2] - plane[2]
    near = (abs(positions[:, :2]) < 20).all(axis=1)
    if eligible_road is not None:
        near &= eligible_road.ravel()
    candidates = np.flatnonzero(
        near
        & (total < 0.18)
        & (dz > -0.16)
        & (dz < 0.23)
        & (abs(distance.ravel() - ground.ravel()) < 0.85)
    )
    if not len(candidates):
        return
    measured = scene.xyz[: scene.returns]
    height = measured[:, 2] - measured[:, :2] @ plane[:2] - plane[2]
    hazards = measured[
        (height > 0.29) & (height < 3.5) & (abs(measured[:, :2]) < 21).all(axis=1), :2
    ]
    if len(hazards):
        dist, _ = cKDTree(hazards).query(
            positions[candidates, :2], distance_upper_bound=0.45
        )
        candidates = candidates[np.isinf(dist)]
    weak = np.clip((0.18 - total[candidates]) / 0.14, 0, 1)
    for entry, old_from_current in scene.history:
        local = old_from_current.apply(positions[candidates])
        dist, _ = entry.surface.query(
            local * [1.0, 1.0, 2.5], distance_upper_bound=0.45
        )
        eligible = np.flatnonzero(dist < 0.45)
        if not len(eligible):
            continue
        ids = candidates[eligible]
        geometry = np.clip((0.45 - dist[eligible]) / 0.17, 0, 1)
        age = (scene.timestamp_us - entry.timestamp_us) / 1e6
        visibility = entry.visibility if eligible_road is None else entry.confirmed_visibility
        for camera, front in zip(entry.cameras, visibility):
            if front is None:
                continue
            i, w, sample = _photograph(
                camera, front, local[eligible], None, historical=True, confirm_depth=eligible_road is not None
            )
            w = (
                np.maximum(w - 0.018, 0)
                * weak[eligible[i]]
                * geometry[i]
                * np.exp(-2.5 * age)
            )
            total[ids[i]] += w
            rgb[ids[i]] += w[:, None] * sample
