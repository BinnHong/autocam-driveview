"""Camera overlays and a scan-only surround view, drawn from one sensor packet."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter


def render_camera(cameras, plane, driving, size):
    if not cameras:
        raise ValueError("No camera exposure in this frame")
    # Prefer a wide forward view even when a narrower telephoto is better aligned.
    index = max(
        range(len(cameras)),
        key=lambda k: (
            "front_wide" in cameras[k].name,
            cameras[k].camera_to_ego.rotation.apply([0.0, 0.0, 1.0])[0],
        ),
    )
    camera = cameras[index]
    image = Image.fromarray(camera.image)
    w, h = image.size
    overlay = Image.new("RGBA", image.size)
    pen = ImageDraw.Draw(overlay)
    if driving is not None and plane is not None:
        for _, ends in driving.lanes:
            xy = np.linspace(*ends, 160)
            world = np.column_stack([xy, xy @ plane[:2] + plane[2] + 0.025])
            rays = camera.camera_to_ego.inv().apply(world)
            ahead = rays[:, 2] > 1
            with np.errstate(divide="ignore", invalid="ignore"):
                uv = camera.model.ray2pixel(rays[ahead])
            # The lower edge of the wide view shows the hood.
            good = (
                np.isfinite(uv).all(axis=1)
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < w)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < h * 0.81)
            )
            chunks = np.split(
                np.flatnonzero(good),
                np.flatnonzero(np.diff(np.flatnonzero(good)) > 1) + 1,
            )
            for run in chunks:
                if len(run) > 1:
                    path = list(map(tuple, uv[run]))
                    pen.line(path, fill=(12, 33, 36, 100), width=max(3, w // 320))
                    pen.line(path, fill=(147, 240, 224, 210), width=max(2, w // 570))
    if driving is not None and index < len(driving.detections):
        for box, label, score in driving.detections[index]:
            x0, y0, x1, y1 = np.clip(box, [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1])
            sw, sh = x1 - x0, y1 - y0
            if score < 0.48 or min(sw, sh) < w * 0.009:
                continue
            color = (255, 188, 125, 240) if label == 0 else (237, 245, 222, 226)
            arm = max(4, min(sw * 0.20, sh * 0.22, w * 0.014))
            for x, dx in ((x0, 1), (x1, -1)):
                for y, dy in ((y0, 1), (y1, -1)):
                    corners = [(x + dx * arm, y), (x, y), (x, y + dy * arm)]
                    pen.line(corners, fill=(15, 24, 30, 130), width=max(4, w // 290))
                    pen.line(corners, fill=color, width=max(2, w // 560))
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (12, 18, 22))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def render_scan(points, plane, driving, yaw=0, elevation=17, size=(960, 600)):
    w, h = size
    yaw, pitch = np.deg2rad([yaw, np.clip(elevation + 9, 8, 86)])
    forward = np.array(
        [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    )
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    up = np.cross(right, forward)
    eye = np.array([8.0, 0.0, 0.0]) - 22 * forward
    focal = 0.74 * w

    def project(p):
        delta = p - eye
        depth = delta @ forward
        divisor = np.maximum(depth, 0.25)
        return np.column_stack(
            [
                w * 0.5 + focal * (delta @ right) / divisor,
                h * 0.53 - focal * (delta @ up) / divisor,
            ]
        ), depth

    p = np.asarray(points)
    p = p[np.isfinite(p).all(axis=1)]
    radius = np.hypot(p[:, 0] - 1.2, p[:, 1])
    body = (p[:, 0] > -2.1) & (p[:, 0] < 4.25) & (abs(p[:, 1]) < 1.2)
    valid = (radius < 70) & (p[:, 2] < 12) & (p[:, 2] > -3) & ~body
    p, radius = p[valid], radius[valid]
    coords, depth = project(p)
    good = (
        (depth > 1)
        & (coords[:, 0] >= 0)
        & (coords[:, 0] < w)
        & (coords[:, 1] >= 0)
        & (coords[:, 1] < h)
    )
    p, radius = p[good], radius[good]
    u, v = coords[good].astype(int).T
    height = p[:, 2] if plane is None else p[:, 2] - (p[:, :2] @ plane[:2] + plane[2])
    traffic = np.zeros(len(p), bool)
    if driving is not None:
        for _, obj in driving.objects:
            delta = p[:, :2] - obj.xy
            near = (
                (abs(delta[:, 0]) < obj.length * 0.65 + 1)
                & (abs(delta[:, 1]) < obj.length * 0.65 + 1)
                & (height > 0.18)
                & (height < 3.5)
            )
            dx, dy = delta[near].T
            c, s = np.cos(obj.angle), np.sin(obj.angle)
            traffic[near] |= (abs(c * dx + s * dy) < obj.length * 0.58 + 0.25) & (
                abs(-s * dx + c * dy) < obj.width * 0.58 + 0.2
            )
    # Additive scan display. Only occupied pixels emit light; overlapping returns
    # increase brightness and depth remains legible without triangulating gaps.
    ground = height < 0.20
    layers = []
    for mask in (ground, ~ground & ~traffic, traffic):
        field = np.zeros((h, w), "f4")
        gain = np.exp(-radius[mask] / 72)
        np.add.at(field, (v[mask], u[mask]), gain.astype("f4"))
        light = 1 - np.exp(-field * 1.3)
        layers.append(light)
    lanes = Image.new("L", size)
    pen = ImageDraw.Draw(lanes)
    if driving is not None and plane is not None:
        for _, ends in driving.lanes:
            xy = np.linspace(*ends, 120)
            uv, d = project(np.column_stack([xy, xy @ plane[:2] + plane[2] + 0.03]))
            valid = (
                (d > 1)
                & (uv[:, 0] > -2)
                & (uv[:, 0] < w + 2)
                & (uv[:, 1] > -2)
                & (uv[:, 1] < h + 2)
            )
            if valid.sum() > 1:
                pen.line(
                    list(map(tuple, uv[valid])), fill=200, width=max(1, round(w / 700))
                )
    colors = np.array([[78, 151, 167], [152, 206, 215], [255, 167, 89]])
    background = np.array([8, 16, 25], dtype="f4")
    vertical = np.linspace(0, 1, h, dtype="f4")[:, None, None]
    image = np.broadcast_to(background + (1 - vertical) * [5, 10, 14], (h, w, 3)).copy()
    for i, (layer, color) in enumerate(zip(layers, colors)):
        core = (
            layer
            if i == 0
            else np.maximum(
                layer, (0.68 if i == 2 else 0.44) * maximum_filter(layer, 3)
            )
        )
        glow = gaussian_filter(layer, 1.15)
        brightness = np.clip(core + (0.78 if i == 2 else 0.25) * glow, 0, 1)
        image += brightness[:, :, None] * (color - background)
    image += np.asarray(lanes)[:, :, None].astype("f4") / 255 * np.array([81, 160, 147])
    result = Image.fromarray(np.clip(image, 0, 255).astype("u1"))
    # A planar heading mark identifies the sensor origin when the body occludes road returns.
    arrow = np.array(
        [[2.15, 0, 0.03], [0.30, 0.47, 0.03], [0.71, 0, 0.03], [0.30, -0.47, 0.03]]
    )
    uv, d = project(arrow)
    if np.all(d > 1):
        pen = ImageDraw.Draw(result)
        pen.polygon(
            list(map(tuple, uv)),
            fill=(195, 248, 226),
            outline=(225, 255, 244),
            width=max(1, round(w / 550)),
        )
    return result
