"""Schematic, depth-tested driving view of observed traffic and road markings."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from driveview.rendering.surfaces import draw_vehicle, rasterize
from driveview.rendering.vehicle import GLASS, PAINT, PALETTE, vehicle_mesh


@lru_cache(maxsize=1)
def traffic_car():
    v, n, faces, material = vehicle_mesh()
    v = v.copy()
    v[:, 0] -= 1.285
    # Flat, cool-toned paint separates traffic from the brighter instrument car.
    light = np.clip(0.76 + n @ np.array([-0.12, 0.16, 0.22]), 0.4, 1.08)
    color = PALETTE[material].copy()
    color[material==PAINT] = [151,169,187]
    color[material==GLASS] = [74,96,120]
    return v, faces, (color * light[:, None]).astype("f4")


def solid(rings, color):
    verts = np.concatenate(rings)
    n = len(rings[0])
    faces = []
    for j in range(len(rings) - 1):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            faces.extend(((a, b, a + n), (a + n, b, b + n)))
    faces.extend((0, k + 1, k) for k in range(1, n - 1))
    last = len(verts) - n
    faces.extend((last, last + k, last + k + 1) for k in range(1, n - 1))
    faces = np.asarray(faces, dtype="i4")
    triangles = verts[faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    shade = 0.8 + normals @ [0.12, 0.16, 0.14]
    colors = np.repeat(shade[:, None] * color, 3, axis=0)
    return (
        triangles.reshape(-1, 3),
        np.arange(faces.size, dtype="i4").reshape(-1, 3),
        colors.astype("f4"),
    )


@lru_cache(maxsize=3)
def other_mesh(kind):
    phi = np.arange(12) * 2 * np.pi / 12
    if kind == "person":
        sections = [
            (0, 0.14, 0.14),
            (0.66, 0.17, 0.18),
            (1.04, 0.18, 0.28),
            (1.32, 0.16, 0.23),
            (1.4, 0.09, 0.09),
            (1.45, 0.12, 0.12),
            (1.6, 0.14, 0.14),
            (1.72, 0.07, 0.07),
        ]
        rings = [
            np.column_stack([a * np.cos(phi), b * np.sin(phi), np.full(12, z)])
            for z, a, b in sections
        ]
        return [solid(rings, np.array([205, 147, 78]))]
    # Bevel the corners of the larger vehicle symbols.
    corners = np.array(
        [
            [0.45, 0.5],
            [-0.45, 0.5],
            [-0.5, 0.43],
            [-0.5, -0.43],
            [-0.45, -0.5],
            [0.45, -0.5],
            [0.5, -0.43],
            [0.5, 0.43],
        ]
    )
    parts = []
    for bot, top, scale, color in (
        (0.22, 1.5, 1, [144, 160, 176]),
        (1.5, 2.68, 0.98, [75, 95, 116]),
        (2.68, 2.82, 0.95, [170, 182, 195]),
    ):
        parts.append(
            solid(
                [np.column_stack([corners * scale, np.full(8, z)]) for z in (bot, top)],
                np.array(color),
            )
        )
    return parts


def render_driving(scene, yaw=0, elevation=17, size=(960, 600)):
    w, h = size
    yaw, pitch = np.deg2rad([yaw, min(elevation + 7, 87)])
    forward = np.array(
        [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    )
    right = np.array([np.sin(yaw), -np.cos(yaw), 0])
    up = np.cross(right, forward)
    eye = np.array([4.3, 0, 0.25]) - 15 * forward
    focal = 0.77 * w

    def project(vertices):
        delta = vertices - eye
        depth = delta @ forward
        safe = np.where(abs(depth) > 0.001, depth, 0.001)
        return np.column_stack(
            [
                w * 0.5 + focal * (delta @ right) / safe,
                h * 0.56 - focal * (delta @ up) / safe,
                depth,
            ]
        ).astype("f4")

    y, x = np.ogrid[:h, :w]
    ray = (
        forward
        + (x - w * 0.5)[:, :, None] * right / focal
        - (y - h * 0.56)[:, :, None] * up / focal
    )
    distance = np.full((h, w), 1e4)
    np.divide(-eye[2], ray[:, :, 2], out=distance, where=ray[:, :, 2] < -0.001)
    ground = eye[:2] + ray[:, :, :2] * distance[:, :, None]
    fade = np.clip(np.exp(-distance / 46), 0, 1)
    horizon = np.array([228, 235, 240])
    image = horizon + (np.array([124, 141, 154]) - horizon) * fade[:, :, None]
    sky = ray[:, :, 2] > 0
    image[sky] -= np.clip(ray[:, :, 2][sky] * 52, 0, 24)[:, None] * [1, 0.69, 0.29]
    xx, yy = ground[:, :, 0], ground[:, :, 1]
    # Display paint and curb evidence only over the range supported by this scan.
    for side, ends in scene.edges:
        a, b = ends
        line = a[1] + (xx - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
        extent = np.clip(np.minimum(xx - a[0], b[0] - xx) / 2, 0, 1)
        outer = np.clip((yy - line) * side / 1.4, 0, 1) * extent * fade
        image += outer[:, :, None] * [8, 14, 10]
        edge = np.clip(1 - abs(yy - line) / 0.16, 0, 1) * extent * fade
        image += edge[:, :, None] * [33, 38, 38]
    for side, ends in scene.lanes:
        a, b = ends
        line = a[1] + (xx - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
        extent = np.clip(np.minimum(xx - a[0] + 0.2, b[0] - xx + 0.2) / 1.4, 0, 1)
        marking = (
            np.clip(
                (0.085 - abs(yy - line)) * focal / np.maximum(distance, 1) + 0.5, 0, 1
            )
            * extent
        )
        image += ((0.48 + 0.52 * fade) * marking)[:, :, None] * (
            np.array([248, 250, 249]) - image
        )

    zbuf = np.full((h, w), np.inf, "f4")
    shadow = Image.new("L", (w, h))
    draw = ImageDraw.Draw(shadow)
    phi = np.arange(32) * 2 * np.pi / 32

    def ellipse(center, angle, length, width, alpha):
        axes = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        p = (
            np.column_stack([0.53 * length * np.cos(phi), 0.57 * width * np.sin(phi)])
            @ axes
            + center
        )
        screen = project(np.column_stack([p, np.zeros(len(p))]))
        if screen[:, 2].min() > 0.4:
            draw.polygon([tuple(v) for v in screen[:, :2]], fill=alpha)

    ellipse([1.28, 0], 0, 4.65, 2.05, 85)
    visible = []
    for _, obj in scene.objects:
        pos = project(np.array([[*obj.xy, 0.7]]))[0]
        margin = focal * (obj.length / 2 + 1) / max(pos[2], 1)
        if (
            pos[2] > 0.4
            and -margin < pos[0] < w + margin
            and -margin < pos[1] < h + margin
        ):
            visible.append(obj)
            ellipse(obj.xy, obj.angle, obj.length, obj.width, 63)
    image *= (
        1 - np.asarray(shadow.filter(ImageFilter.GaussianBlur(3)))[:, :, None] / 255
    )
    image = np.clip(image, 0, 255).astype("u1")
    for obj in visible:
        scale = (
            [obj.length / 4.65, obj.width / 2.16, 1.09]
            if obj.kind == "car"
            else [1, 1, 1]
        )
        if obj.kind in ("truck", "bus"):
            scale = [obj.length, obj.width, 1]
        meshes = [traffic_car()] if obj.kind == "car" else other_mesh(obj.kind)
        c, s = np.cos(obj.angle), np.sin(obj.angle)
        rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        for v, f, color in meshes:
            pos = (v * scale) @ rotation + [*obj.xy, 0.0]
            rasterize(project(pos), f, color, zbuf, image)
    draw_vehicle(project, eye, zbuf, image)
    return Image.fromarray(image)
