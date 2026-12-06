"""Causal driving perception from camera images, a deskewed scan and vehicle pose."""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.ndimage import maximum_filter1d
from scipy.optimize import linear_sum_assignment

from driveview.enhancement.completion import download_verified
from driveview.paths import MODEL_DIR
from driveview.rendering.reality import _photograph

MODEL = MODEL_DIR / "yolox_s.onnx"
# Typical footprint used when a sensor sees just the nearest side.
CLASSES = {
    0: ("person", 0.55, 0.55),
    2: ("car", 4.55, 1.85),
    5: ("bus", 10.0, 2.55),
    7: ("truck", 6.5, 2.4),
}


def fetch_weights():
    download_verified(
        MODEL,
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    )


@lru_cache(maxsize=1)
def detector():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])


def detect(image):
    model = detector()
    _, _, h, w = model.get_inputs()[0].shape
    scale = min(w / image.shape[1], h / image.shape[0])
    size = (int(image.shape[1] * scale), int(image.shape[0] * scale))
    canvas = np.full((h, w, 3), 114, "f4")
    canvas[: size[1], : size[0]] = np.asarray(
        Image.fromarray(image).resize(size, Image.Resampling.BILINEAR)
    )[:, :, ::-1]
    output = model.run(
        None, {model.get_inputs()[0].name: canvas.transpose(2, 0, 1)[None]}
    )[0][0]
    labels = output[:, 5:].argmax(axis=1)
    scores = output[:, 4] * output[np.arange(len(output)), 5 + labels]
    valid = (scores >= 0.35) & np.isin(labels, list(CLASSES))
    grids, strides = [], []
    for stride in (8, 16, 32):
        y, x = np.mgrid[: h // stride, : w // stride]
        grids.append(np.column_stack([x.ravel(), y.ravel()]))
        strides.extend([stride] * x.size)
    stride = np.asarray(strides)[valid, None] / scale
    center = (output[valid, :2] + np.vstack(grids)[valid]) * stride
    half = np.exp(output[valid, 2:4]) * stride / 2
    boxes = np.column_stack((center - half, center + half))
    order = scores[valid].argsort()[::-1]
    selected = []
    while len(order):
        k, rest = order[0], order[1:]
        box = boxes[k]
        selected.append((box, labels[valid][k], scores[valid][k]))
        area = np.maximum(
            0,
            np.minimum(box[2:], boxes[rest, 2:]) - np.maximum(box[:2], boxes[rest, :2]),
        ).prod(axis=1)
        union = (
            np.prod(box[2:] - box[:2])
            + np.prod(boxes[rest, 2:] - boxes[rest, :2], axis=1)
            - area
        )
        order = rest[area < 0.50 * union]
    return selected


@dataclass
class Object:
    kind: str
    xy: np.ndarray
    angle: float
    length: float
    width: float
    score: float


def lift(box, label, score, uv, points, ranges, origin):
    middle = (box[:2] + box[2:]) / 2
    relative = (uv - middle) / np.maximum(box[2:] - box[:2], 1)
    inside = (abs(relative[:, 0]) < 0.45) & (abs(relative[:, 1]) < 0.41)
    if inside.sum() < 6:
        return None
    dist = ranges[inside]
    bins = np.floor(dist / 0.65).astype(int)
    hist = np.bincount(bins, weights=1 - abs(relative[inside, 0]), minlength=4)
    peak = np.argmax(np.convolve(hist, [0.4, 1, 0.4], mode="same"))
    cluster = points[inside][abs(dist - (peak + 0.5) * 0.65) < 2.0, :2]
    if len(cluster) < 6:
        return None
    kind, length, width = CLASSES[label]
    axis = np.array([1.0, 0.0])
    if len(cluster) > 10 and kind != "person":
        _, axes = np.linalg.eigh(np.cov(cluster.T))
        major = axes[:, -1]
        span = np.diff(np.percentile(cluster @ major, [5, 95]))[0]
        if span > 2.25:
            axis = major if major[0] >= 0 else -major
        elif span > 1 and abs(major[1]) > 0.86:
            axis = np.array([major[1], -major[0]]) * np.sign(major[1])
    basis = np.column_stack([axis, [-axis[1], axis[0]]])
    lo, hi = np.percentile(cluster @ basis, [5, 95], axis=0)
    center = (lo + hi) / 2
    toward = center - origin[:2] @ basis
    center += (
        0.5
        * np.maximum(0, [length, width] - (hi - lo))
        * toward
        / max(1.0, np.linalg.norm(toward))
    )
    return Object(
        kind, basis @ center, np.arctan2(axis[1], axis[0]), length, width, score
    )


def objects_from_scan(points, cameras, plane, detections):
    x, y, z = points.T
    height = z - (x * plane[0] + y * plane[1] + plane[2])
    own = (x > -1.6) & (x < 4.5) & (abs(y) < 1.4)
    points = points[(height > 0.24) & (height < 3.8) & (np.hypot(x, y) < 65) & ~own]
    proposals = []
    for camera, boxes in zip(cameras, detections):
        if not boxes:
            continue
        rays = camera.camera_to_ego.inv().apply(points)
        front = rays[:, 2] > 0.4
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = camera.model.ray2pixel(rays[front])
        visible = points[front]
        ranges = np.linalg.norm(rays[front], axis=1)
        for box, label, score in boxes:
            obj = lift(
                box, label, score, uv, visible, ranges, camera.camera_to_ego.translation
            )
            if obj is not None:
                proposals.append(obj)
    result = []
    for obj in sorted(proposals, key=lambda item: -item.score):
        if all(
            (obj.kind == "person") != (other.kind == "person")
            or np.linalg.norm(other.xy - obj.xy) > min(obj.length * 0.55, 2.5)
            for other in result
        ):
            result.append(obj)
    return result


def lane_observations(cameras, plane):
    # Compare a thin bright marking with pavement immediately on either side.
    xs, ys = np.arange(-8, 34, 0.25), np.arange(-4.1, 4.11, 0.05)
    x, y = np.meshgrid(xs, ys, indexing="ij")
    positions = np.column_stack(
        [x.ravel(), y.ravel(), (plane[0] * x + plane[1] * y + plane[2]).ravel()]
    )
    weight = np.zeros(x.size)
    luminance = np.zeros(x.size)
    for camera in cameras:
        ids, w, rgb = _photograph(camera, None, positions, None)
        weight[ids] += w
        luminance[ids] += w * (rgb @ [0.27, 0.61, 0.12])
    image = (luminance / np.maximum(weight, 0.001)).reshape(x.shape)
    contrast = np.zeros_like(image)
    contrast[:, 4:-4] = image[:, 4:-4] - np.maximum(image[:, 8:], image[:, :-8])
    contrast[(weight.reshape(x.shape) < 0.03)] = 0
    peak = maximum_filter1d(np.clip(contrast, 0, 36), 3, axis=1)
    lanes = []
    for side in (-1, 1):
        offsets, slopes = np.meshgrid(
            side * np.arange(1.05, 3.36, 0.05), np.arange(-0.12, 0.121, 0.008)
        )
        prediction = offsets.ravel()[:, None] + slopes.ravel()[:, None] * xs
        index = np.rint((prediction - ys[0]) / 0.05).astype(int)
        profiles = peak[np.arange(len(xs)), np.clip(index, 0, len(ys) - 1)]
        profiles[(index < 0) | (index >= len(ys))] = 0
        # Cap evidence per metre so bright bumpers cannot dominate a line fit.
        blocks = profiles.reshape(len(profiles), -1, 4).max(axis=2)
        best = np.argmax(np.minimum(blocks, 18).sum(axis=1))
        support = np.flatnonzero(blocks[best] > 7)
        if len(support) < 6 or np.ptp(support) < 9:
            continue
        start, end = xs[support[0] * 4], xs[support[-1] * 4 + 3]
        coef = slopes.ravel()[best]
        offset = offsets.ravel()[best]
        ends = np.array([[start, offset + coef * start], [end, offset + coef * end]])
        lanes.append((side, ends))
    return lanes


def road_edges(points, plane):
    # Look for a persistent low step rising outwards from flat pavement.
    x, y, z = points.T
    height = z - x * plane[0] - y * plane[1] - plane[2]
    near = (x >= -8) & (x < 32) & (abs(y) < 12) & (abs(height) < 0.65)
    ix = np.floor(x[near] + 8).astype(int)
    iy = np.floor((y[near] + 12) * 5).astype(int)
    low = np.full((40, 120), np.inf)
    np.minimum.at(low, (ix, np.minimum(119, iy)), height[near])
    xs = np.arange(40) - 7.5
    edges = []
    for side in (-1, 1):
        off, slope = np.meshgrid(
            np.arange(2.8, 10.8, 0.2) * side, np.arange(-0.15, 0.151, 0.015)
        )
        yhat = off.ravel()[:, None] + slope.ravel()[:, None] * xs
        j = np.clip(((yhat + 12) * 5).astype(int), 3, 116)
        inner = np.minimum(
            low[np.arange(40), j - side], low[np.arange(40), j - 2 * side]
        )
        outer = np.minimum(
            low[np.arange(40), j + side], low[np.arange(40), j + 2 * side]
        )
        with np.errstate(invalid="ignore"):
            rise = outer - inner
        support = (abs(inner) < 0.12) & (rise > 0.07) & (rise < 0.27)
        best = support.sum(axis=1).argmax()
        valid = np.flatnonzero(support[best])
        if len(valid) >= 9 and np.ptp(valid) >= 12:
            k = valid[[0, -1]]
            edges.append((side, np.column_stack((xs[k], yhat[best, k]))))
    return edges


@dataclass
class Track:
    obj: Object
    velocity: np.ndarray
    seen: int
    hits: int
    number: int


@dataclass
class DrivingScene:
    objects: list
    lanes: list
    edges: list
    detections: list = field(default_factory=list)
    observed_vehicle_ids: frozenset = frozenset()


class Perception:
    def __init__(self):
        self.tracks = []
        self.lanes = {}
        self.previous = None
        self.next_id = 1

    def update(self, timestamp, points, cameras, pose, plane):
        if self.previous is None or not 0 < timestamp - self.previous <= 500_000:
            self.tracks.clear()
            self.lanes.clear()
        dt = 0 if self.previous is None else max(0, (timestamp - self.previous) / 1e6)
        self.previous = timestamp
        detections = [detect(camera.image) for camera in cameras]
        found = objects_from_scan(points, cameras, plane, detections) if plane is not None else []
        observed_lanes = lane_observations(cameras, plane) if plane is not None else []
        edges = road_edges(points, plane) if plane is not None else []
        yaw = np.arctan2(*pose.rotation.apply([1, 0, 0])[:2][::-1])
        for obj in found:
            h = plane[:2] @ obj.xy + plane[2]
            obj.xy = pose.apply([*obj.xy, h])[:2]
            obj.angle += yaw
        for track in self.tracks:
            track.obj.xy = track.obj.xy + track.velocity * dt
        matched = set()
        if self.tracks and found:
            distances = np.array(
                [
                    [
                        np.linalg.norm(t.obj.xy - o.xy)
                        if (t.obj.kind == "person") == (o.kind == "person")
                        else 1e5
                        for o in found
                    ]
                    for t in self.tracks
                ]
            )
            for i, j in zip(
                *linear_sum_assignment(np.where(distances < 3.2, distances, 1e5))
            ):
                if distances[i, j] >= 3.2:
                    continue
                t, o = self.tracks[i], found[j]
                error = o.xy - t.obj.xy
                t.obj.xy += 0.65 * error
                t.velocity += 0.12 * error / max(0.05, dt)
                angle_delta = (o.angle - t.obj.angle + np.pi / 2) % np.pi - np.pi / 2
                t.obj.angle += 0.24 * angle_delta
                t.seen, t.hits = timestamp, t.hits + 1
                matched.add(j)
        self.tracks = [t for t in self.tracks if timestamp - t.seen <= 300_000]
        for j, obj in enumerate(found):
            if j not in matched:
                self.tracks.append(Track(obj, np.zeros(2), timestamp, 1, self.next_id))
                self.next_id += 1
        inv = pose.inv()

        # Use the full road-plane height in both transforms on sloped streets.
        def world_ground(xy):
            z = plane[0] * xy[..., 0] + plane[1] * xy[..., 1] + plane[2]
            return pose.apply(np.column_stack([xy, z]))

        for side, ends in observed_lanes:
            if side in self.lanes and timestamp - self.lanes[side][0] <= 300_000:
                old = inv.apply(self.lanes[side][1])[:, :2]
                if old[1, 0] > old[0, 0] + 1:
                    old_y = (
                        old[0, 1]
                        + (ends[:, 0] - old[0, 0])
                        * np.diff(old[:, 1])[0]
                        / np.diff(old[:, 0])[0]
                    )
                    if max(abs(old_y - ends[:, 1])) < 0.8:
                        ends[:, 1] = 0.65 * old_y + 0.35 * ends[:, 1]
            self.lanes[side] = timestamp, world_ground(ends)
        lanes = [
            (side, inv.apply(world)[:, :2])
            for side, (seen, world) in self.lanes.items()
            if timestamp - seen <= 300_000
        ]
        visible = []
        for t in self.tracks:
            if t.hits < 2 and (
                t.obj.kind == "person" or t.obj.score < 0.58 or t.seen != timestamp
            ):
                continue
            rotation = pose.rotation.as_matrix()
            grade = np.zeros(3) if plane is None else plane
            horizontal = rotation[:2, :2] + np.outer(rotation[:2, 2], grade[:2])
            center = np.linalg.solve(
                horizontal, t.obj.xy - pose.translation[:2] - rotation[:2, 2] * grade[2]
            )
            angle = t.obj.angle
            if (
                np.linalg.norm(t.velocity) > 1.8
                and t.velocity @ [np.cos(angle), np.sin(angle)] < 0
            ):
                angle += np.pi
            visible.append(
                (
                    t.number,
                    Object(
                        t.obj.kind,
                        center,
                        angle - yaw,
                        t.obj.length,
                        t.obj.width,
                        t.obj.score,
                    ),
                )
            )
        observed_vehicle_ids = frozenset(
            t.number for t in self.tracks if t.seen == timestamp and t.obj.kind in {"car", "truck", "bus"}
        )
        return DrivingScene(visible, lanes, edges, detections, observed_vehicle_ids)


if __name__ == "__main__":
    fetch_weights()
    print("YOLOX-S weights verified")
