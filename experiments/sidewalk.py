"""Replay the 1-second PAI sidewalk experiment from prepared sensor packets.

From the repository root, run python -m experiments.sidewalk INPUT OUTPUT.
The study geometry contains five time-aligned LiDAR scans per output (0.4 s).
Camera masks exclude detected road users; the previous render supplies the
unchanged foreground. Requires the project models and OpenCV headless.
"""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    distance_transform_edt,
    gaussian_filter,
    label,
    maximum_filter,
)
from scipy.spatial import cKDTree
from scipy.spatial.transform import RigidTransform

from driveview.enhancement.completion import session
from driveview.datasets.pai import CameraIntrinsics
from driveview.rendering.reality import D_ELEVATION
from driveview.perception.landmarks import (
    intersect_walls,
    sidewalk_patch,
    triangulate_tracks,
    vertical_patches,
)

FRONT_WIDE = "camera_front_wide_120fov"
CROSS_LEFT = "camera_cross_left_120fov"
CROP_HEIGHT, CROP_WIDTH = 240, 465
rows, cols = np.indices((CROP_HEIGHT, CROP_WIDTH))
pitch = np.deg2rad(D_ELEVATION)
forward = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
right = np.array([0.0, -1.0, 0.0])
up = np.cross(right, forward)
rays = (
    forward
    + (cols - 480)[:, :, None] * right / 614.4
    - (rows - 318)[:, :, None] * up / 614.4
)


def project(points, eye):
    q = points - eye
    z = q @ forward
    safe = np.where(abs(z) > 0.001, z, 0.001)
    return np.column_stack(
        [480 + 614.4 * (q @ right) / safe, 318 - 614.4 * (q @ up) / safe, z]
    ).astype("f4")


def feather_mask(m, inner, outer):
    if not m.any():
        return np.zeros(m.shape, float)
    if m.all():
        return np.ones(m.shape, float)
    dist = distance_transform_edt(m) - distance_transform_edt(~m)
    t = np.clip((dist + outer) / (inner + outer), 0, 1)
    return t * t * (3 - 2 * t)


def anchor_depth(uv, initial_depth):
    # Correct inverse depth inside neighbourhoods supported by fixed landmarks.
    if len(uv) < 4:
        return initial_depth, np.zeros_like(initial_depth)
    cells = np.floor(uv[:, :2] / 3).astype(int)
    _, order = np.unique(cells, axis=0, return_index=True)
    q = uv[order]
    if len(q) < 2:
        return initial_depth, np.zeros_like(initial_depth)
    x, y = np.rint(q[:, :2]).astype(int).T
    delta = np.log(q[:, 2] / initial_depth[y, x]).clip(-0.65, 0.65)
    tree = cKDTree(q[:, :2])
    dist, ii = tree.query(
        np.stack((cols, rows), axis=-1).reshape(-1, 2), k=min(9, len(q))
    )
    w = np.exp(-0.5 * (dist / 15) ** 2) / (3 + dist)
    ds = delta[ii]
    order = np.argsort(ds, axis=1)
    cs = np.cumsum(np.take_along_axis(w, order, 1), axis=1)
    idx = np.minimum((cs < cs[:, -1:] * 0.5).sum(1), order.shape[1] - 1)
    med = np.take_along_axis(ds, order, 1)[np.arange(len(ds)), idx]
    w *= np.exp(-abs(ds - med[:, None]) / 0.095)
    correction = (ds * w).sum(1) / np.maximum(w.sum(1), 1e-7)
    conf = np.clip((28 - dist[:, 0]) / 16, 0, 1) * np.clip(w.sum(1) / 0.15, 0, 1)
    conf = conf.reshape(CROP_HEIGHT, CROP_WIDTH)
    correction = correction.reshape(CROP_HEIGHT, CROP_WIDTH)
    return initial_depth * np.exp(gaussian_filter(correction * conf, 2)), conf


def fill_small_holes(rgb, mask):
    if not mask.any():
        return rgb
    img = (
        cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        .astype("f4")
        .transpose(2, 0, 1)[None]
        / 255
    )
    small = cv2.resize(mask.astype("f4"), (512, 512), interpolation=cv2.INTER_NEAREST)
    s = session()
    pred = s.run(
        None, {s.get_inputs()[0].name: img, s.get_inputs()[1].name: small[None, None]}
    )[0]
    pred = cv2.resize(pred[0].transpose(1, 2, 0), (CROP_WIDTH, CROP_HEIGHT)).clip(
        0, 255
    )
    out = rgb.copy()
    out[mask] = np.rint(pred[mask]).astype("u1")
    return out


class SidewalkTrial:
    def __init__(self, directory, clip_id=None):
        self.directory = directory
        self.camera = lru_cache(maxsize=32)(self.camera)
        self.seed_points = lru_cache(maxsize=16)(self.seed_points)
        table = pd.read_parquet(directory / "camera_intrinsics.parquet")
        if "clip_id" in table.index.names:
            marker = directory / "clip-id.txt"
            if clip_id is None and marker.is_file():
                clip_id = marker.read_text().strip()
            if clip_id is None:
                candidates = table.index.get_level_values("clip_id").unique()
                if len(candidates) != 1:
                    raise ValueError("Select the calibration using --clip-id or clip-id.txt")
                clip_id = candidates[0]
            table = table.xs(clip_id, level="clip_id")
        self.models = CameraIntrinsics.from_intrinsics_df(table).camera_models

    def camera(self, frame_index, camera_name):
        key = "wide" if camera_name == FRONT_WIDE else "left"
        with np.load(self.directory / f"{key}-{frame_index}.npz") as c:
            pose = RigidTransform.from_matrix(c["pose"])
            mask = c["mask"]
        with Image.open(self.directory / f"{key}-{frame_index}.png") as im:
            image = np.array(im)
        return pose, image, mask

    def seed_points(self, seed, camera_name):
        obs = np.load(self.directory / f"track{seed}.npy")
        poses = [
            self.camera(frame_index, camera_name)[0]
            for frame_index in range(seed, seed + 3)
        ]
        ids, world = triangulate_tracks(obs[:3], poses, self.models[camera_name])
        return obs[:, ids], world

    def landmarks(self, frame_index, camera_name):
        points = []
        for seed in range(frame_index - 4, frame_index - 1):
            obs, world = self.seed_points(seed, camera_name)
            ok = np.ones(len(world), bool)
            for idx in range(3, frame_index - seed + 1):
                loc = self.camera(seed + idx, camera_name)[0].inv().apply(world)
                uv = self.models[camera_name].ray2pixel(loc)
                ok &= np.linalg.norm(uv - obs[idx], axis=1) < 1.65
            points.append(world[ok])
        return np.vstack(points)

    def sample(self, z, frame_index, geometry, camera_name):
        cam, image, mask = self.camera(frame_index, camera_name)
        ego = RigidTransform.from_matrix(geometry["pose"])
        pos = geometry["eye"] + rays * z[:, :, None]
        loc = (cam.inv() * ego).apply(pos.reshape(-1, 3))
        uv = (
            self.models[camera_name]
            .ray2pixel(loc)
            .reshape(CROP_HEIGHT, CROP_WIDTH, 2)
            .astype("f4")
        )
        pic = cv2.remap(image, uv, None, cv2.INTER_LINEAR)
        keep = cv2.remap(mask, uv, None, cv2.INTER_NEAREST) > 0
        return pic, keep & (loc[:, 2].reshape(CROP_HEIGHT, CROP_WIDTH) > 0.1)

    def fixed_photo(self, world, reference_index, camera_name):
        camera_pose, image, mask = self.camera(reference_index, camera_name)
        loc = camera_pose.inv().apply(world.reshape(-1, 3))
        uv = (
            self.models[camera_name]
            .ray2pixel(loc)
            .reshape(CROP_HEIGHT, CROP_WIDTH, 2)
            .astype("f4")
        )
        photo = cv2.remap(image, uv, None, cv2.INTER_LINEAR)
        ok = cv2.remap(mask, uv, None, cv2.INTER_NEAREST) > 0
        return photo, ok & (loc[:, 2].reshape(CROP_HEIGHT, CROP_WIDTH) > 0.1)

    def patch_texture(self, frame_index, geometry, z, mask, present, base):
        # Reuse the same real exposure across up to three outputs. No rendered
        # previous image enters the next frame; there is no recursive long history.
        reference = (frame_index // 3) * 3 - 1
        assert 1 <= frame_index - reference <= 3
        pos = (
            RigidTransform.from_matrix(geometry["pose"])
            .apply((geometry["eye"] + rays * z[:, :, None]).reshape(-1, 3))
            .reshape(CROP_HEIGHT, CROP_WIDTH, 3)
        )
        old, ok = self.fixed_photo(pos, reference, FRONT_WIDE)
        # Geometry must give the same appearance on a patch in two actual exposures.
        difference = gaussian_filter(abs(old.astype(float) - present).mean(2), 1.6)
        weight = np.clip((23 - difference) / 14, 0, 1) * mask * ok
        # Avoid overwriting a different contour when the surface assignment is ambiguous.
        local = gaussian_filter(abs(present.astype(float) - base).mean(2), 2.4)
        weight *= np.clip((43 - local) / 24, 0, 1)
        return old, weight

    def layer(self, frame_index, geometry, old, use_reference):
        prior, wall, ground = geometry["prior"], geometry["wall"], geometry["ground"]
        plane = geometry["plane"]
        eye = geometry["eye"]
        ego = RigidTransform.from_matrix(geometry["pose"])
        pts = geometry["points"]
        dh = pts[:, 2] - pts[:, :2] @ plane[:2] - plane[2]
        patches = vertical_patches(pts[(dh > 0.6) & (dh < 11)])
        measured_wall_depth = intersect_walls(eye, rays, patches)
        keep = (
            np.isfinite(measured_wall_depth)
            & (measured_wall_depth < ground + 3)
            & (measured_wall_depth > wall * 0.6)
            & (measured_wall_depth < wall * 1.65)
        )
        weight = feather_mask(keep, 7, 0) * keep
        background_depth = wall.copy()
        background_depth[keep] = (
            wall[keep] * (1 - weight[keep]) + measured_wall_depth[keep] * weight[keep]
        )
        world = self.landmarks(frame_index, FRONT_WIDE)
        scr = project(ego.inv().apply(world), eye)
        x, y = np.rint(scr[:, :2]).astype(int).T
        inside = (
            (x >= 0) & (x < CROP_WIDTH) & (y >= 0) & (y < CROP_HEIGHT) & (scr[:, 2] > 3)
        )
        scr = scr[inside]
        x, y = x[inside], y[inside]
        old_alpha = geometry["alpha"]
        wallid = (old_alpha[y, x] > 0.35) & (scr[:, 2] < ground[y, x] + 3)
        z, anchor_weight = anchor_depth(scr[wallid], background_depth)
        z = np.minimum(z, ground)
        _, source_visible = self.sample(z, frame_index, geometry, FRONT_WIDE)
        guard = geometry["guard"]
        # Preserve foreground silhouettes and avoid repainting an area hidden in the active source.
        background_alpha = old_alpha * (1 - feather_mask(~source_visible, 1, 5))
        background_alpha[~source_visible | guard] = 0

        out = old.copy()

        # Correct the prior sampling field coherently on the destination image.
        # Mapping isolated near returns straight into a distant photograph folds poles over.
        previous_crop = out[:CROP_HEIGHT, :CROP_WIDTH].copy()
        oldz = geometry["oldz"]

        def source_uv(dep):
            positions = eye + rays * dep[:, :, None]
            cam_pose = self.camera(frame_index, FRONT_WIDE)[0]
            loc = (cam_pose.inv() * ego).apply(positions.reshape(-1, 3))
            return (
                self.models[FRONT_WIDE]
                .ray2pixel(loc)
                .reshape(CROP_HEIGHT, CROP_WIDTH, 2)
            )

        uv0 = source_uv(oldz)
        uvnew = source_uv(z)
        du = uvnew - uv0
        jx = np.gradient(uv0, axis=1)
        jy = np.gradient(uv0, axis=0)
        det = jx[:, :, 0] * jy[:, :, 1] - jy[:, :, 0] * jx[:, :, 1]
        safe = np.where(abs(det) > 0.08, det, 1)
        dx = (du[:, :, 0] * jy[:, :, 1] - du[:, :, 1] * jy[:, :, 0]) / safe
        dy = (jx[:, :, 0] * du[:, :, 1] - jx[:, :, 1] * du[:, :, 0]) / safe
        size = np.hypot(dx, dy)
        valid = (
            (abs(det) > 0.08)
            & (background_alpha > 0.16)
            & (keep | (anchor_weight > 0.15))
            & np.isfinite(size)
        )
        # Global foreground/far-background transitions often have displacements of tens
        # of pixels. Only a smooth, bounded change is supported on this layer.
        saturation = 6 / np.maximum(size, 6)
        evidence = valid.astype("f4") * np.where(keep, 1.0, anchor_weight)
        norm = gaussian_filter(evidence, 9)
        dx = gaussian_filter(
            np.where(valid, dx * saturation, 0) * evidence, 9
        ) / np.maximum(norm, 0.10)
        dy = gaussian_filter(
            np.where(valid, dy * saturation, 0) * evidence, 9
        ) / np.maximum(norm, 0.10)
        displacement = np.stack((dx, dy), axis=-1)
        grid = np.stack((cols, rows), axis=-1)
        warp = (grid + displacement).astype("f4")
        pic = cv2.remap(
            previous_crop, warp, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        safe_source = (
            cv2.remap((~guard).astype("u1"), warp, None, cv2.INTER_NEAREST) > 0
        )
        blend = np.clip(norm / 0.55, 0, 1) * background_alpha * safe_source
        blend[guard] = 0
        layer = previous_crop * (1 - blend[:, :, None]) + pic * blend[:, :, None]
        # Render each physical wall without interpolating the depth at silhouettes.
        # Mix the photographs in image space only after a multi-exposure agreement check.
        strict = (
            keep
            & (abs(measured_wall_depth - background_depth) < 0.7)
            & (background_alpha > 0.1)
            & ~guard
        )
        wall_for_sample = np.where(strict, measured_wall_depth, prior)
        w = np.zeros((CROP_HEIGHT, CROP_WIDTH))
        if use_reference:
            wp, wok = self.sample(wall_for_sample, frame_index, geometry, FRONT_WIDE)
            wall_alpha = (
                feather_mask(strict & wok, 6, 0) * strict * wok * background_alpha
            )
            keyed, w = self.patch_texture(
                frame_index, geometry, wall_for_sample, wall_alpha, wp, previous_crop
            )
            layer = layer * (1 - w[:, :, None]) + keyed * w[:, :, None]
        keyframe_mask = w > 0.1
        # Raised pavement is fitted separately from the roadway and horizontal extent is measured.
        sw = sidewalk_patch(pts[(pts[:, 1] > 3.0) & (pts[:, 1] < 38)], plane)
        pavement_alpha = np.zeros((CROP_HEIGHT, CROP_WIDTH))
        pavement_support = np.zeros_like(pavement_alpha, bool)
        ok = verify = pavement_support.copy()
        curb_count = 0
        if sw is not None:
            c, tree = sw
            local = ego.inv().apply(world)
            dists = tree.query(local[:, :2])[0]
            dz = local[:, 2] - local[:, :2] @ c[:2] - c[2]
            curb = (dists < 0.75) & (abs(dz) < 0.20)
            curb_count = int(curb.sum())
            if use_reference and curb_count >= 4:
                c = c.copy()
                c[2] += np.clip(np.median(dz[curb]), -0.045, 0.045)
            zd = (eye[2] - eye[:2] @ c[:2] - c[2]) / np.maximum(
                0.001, rays[:, :, :2] @ c[:2] - rays[:, :, 2]
            )
            coords = (eye + rays * zd[:, :, None])[:, :, :2]
            distances = tree.query(coords.reshape(-1, 2), k=4)[0].reshape(
                CROP_HEIGHT, CROP_WIDTH, 4
            )
            a, ok = self.sample(zd, frame_index, geometry, FRONT_WIDE)
            b, verify = self.sample(zd, frame_index, geometry, CROSS_LEFT)
            cd = np.abs(a.astype(float) - b).mean(2)
            depth = geometry["depth"][:CROP_HEIGHT, :CROP_WIDTH].astype("f4")
            visible = (~np.isfinite(depth)) | (abs(depth - zd) < 0.30 + 0.02 * zd)
            pavement_support = (
                (distances[:, :, -1] < 0.87)
                & (zd < 75)
                & (zd > 4)
                & (background_alpha < 0.08)
                & ~guard
                & visible
            )
            reliable = ok & verify & (gaussian_filter(cd, 1.2) < 25)
            pavement_alpha = feather_mask(pavement_support & reliable, 4, 0) * (
                pavement_support & reliable
            )
            pavement_alpha *= np.clip((CROP_WIDTH - cols - 1) / 60, 0, 1) * np.clip(
                (CROP_HEIGHT - rows - 1) / 35, 0, 1
            )
            # A sharp change of content often signals a vertical object painted onto the walk.
            # Suppress conflicting patches while retaining measured local pavement texture.
            color_difference = gaussian_filter(
                abs(a.astype(float) - previous_crop).mean(2), 3
            )
            pavement_alpha *= np.clip((48 - color_difference) / 28, 0, 1)
            residual = a.astype(float) - previous_crop
            bias = gaussian_filter(residual, (6, 6, 0))
            reference_rgb = a
            if use_reference:
                keyed, agreement = self.patch_texture(
                    frame_index, geometry, zd, pavement_alpha, a, previous_crop
                )
                reference_rgb = (
                    a * (1 - agreement[:, :, None]) + keyed * agreement[:, :, None]
                )
            aligned = np.clip(reference_rgb - 0.55 * bias, 0, 255)
            layer = (
                layer * (1 - pavement_alpha[:, :, None])
                + aligned * pavement_alpha[:, :, None]
            )
        rgb = np.rint(layer).astype("u1")
        # AI only patches enclosed small gaps in the supported sidewalk. Photo and object guards prevail.
        seen = pavement_alpha > 0.1
        holes = (
            binary_closing(seen, iterations=3)
            & ~seen
            & pavement_support
            & ~guard
            & ok
            & verify
        )
        labels, num = label(holes)
        counts = np.bincount(labels.ravel(), minlength=num + 1)
        holes &= (counts[labels] >= 6) & (counts[labels] <= 70)
        out[:CROP_HEIGHT, :CROP_WIDTH] = fill_small_holes(rgb, holes)
        changed = (blend > 0) | (w > 0) | (pavement_alpha > 0) | holes
        assert np.array_equal(
            out[:CROP_HEIGHT, :CROP_WIDTH][guard], previous_crop[guard]
        )
        assert np.array_equal(
            out[:CROP_HEIGHT, :CROP_WIDTH][~changed], previous_crop[~changed]
        )
        return out, keyframe_mask

    def frame(self, frame_index):
        with np.load(self.directory / f"geometry-{frame_index}.npz") as f:
            geometry = dict(f)
        with Image.open(self.directory / f"previous-{frame_index}.png") as im:
            old = np.array(im)
        bounded, _ = self.layer(frame_index, geometry, old, False)
        candidate, wall = self.layer(frame_index, geometry, old, True)
        h, w = CROP_HEIGHT, CROP_WIDTH
        a = candidate[:h, :w].copy()
        b = bounded[:h, :w].copy()

        def edges(im):
            gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.75), 32, 72) > 0

        ea, eb = edges(a), edges(b)
        crossed = (ea & (distance_transform_edt(~eb) > 2)) | (
            eb & (distance_transform_edt(~ea) > 2)
        )
        conflict = maximum_filter(crossed, size=11).astype(float)
        reject = np.maximum(conflict, gaussian_filter(conflict, 2)) * maximum_filter(
            wall, size=5
        )
        candidate[:h, :w] = np.rint(
            a * (1 - reject[:, :, None]) + b * reject[:, :, None]
        ).astype("u1")
        return Image.fromarray(candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip-id", help="PAI clip ID for a multi-clip calibration table")
    parser.add_argument("--first", type=int)
    parser.add_argument("--last", type=int)
    args = parser.parse_args()
    available = {
        int(path.stem.removeprefix("geometry-"))
        for path in args.input.glob("geometry-*.npz")
        if path.stem.removeprefix("geometry-").isdigit()
    }
    if not available:
        parser.error("The input contains no prepared geometry frames.")
    first = min(available) if args.first is None else args.first
    last = max(available) if args.last is None else args.last
    if first > last or any(k not in available for k in range(first, last + 1)):
        parser.error("The requested range must contain consecutive prepared frames.")
    cv2.setNumThreads(1)
    trial = SidewalkTrial(args.input, clip_id=args.clip_id)
    args.output.mkdir(parents=True, exist_ok=True)
    for frame_index in range(first, last + 1):
        trial.frame(frame_index).save(
            args.output / f"frame-{frame_index:02}.png", compress_level=2
        )


if __name__ == "__main__":
    main()
