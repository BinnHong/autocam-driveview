"""Surface reconstruction in the virtual camera and CPU triangle rasterization."""

import numpy as np
from numba import njit
from scipy.spatial import Delaunay, QhullError

from driveview.rendering.vehicle import ALLOY, GLASS, HEADLAMP, PAINT, PALETTE, TAILLAMP, vehicle_mesh


@njit(cache=True)
def rasterize(screen, triangles, colors, depth, image):
    """Depth-test triangles and optionally interpolate per-vertex color."""
    h, w = depth.shape
    for ia, ib, ic in triangles:
        ax, ay, az = screen[ia]
        bx, by, bz = screen[ib]
        cx, cy, cz = screen[ic]
        if min(az, bz, cz) < 0.25:
            continue
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-7:
            continue
        for y in range(
            max(0, int(np.ceil(min(ay, by, cy)))),
            min(h - 1, int(np.floor(max(ay, by, cy)))) + 1,
        ):
            for x in range(
                max(0, int(np.ceil(min(ax, bx, cx)))),
                min(w - 1, int(np.floor(max(ax, bx, cx)))) + 1,
            ):
                a = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / den
                b = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / den
                c = 1.0 - a - b
                if min(a, b, c) < -1e-6:
                    continue
                z = 1.0 / (a / az + b / bz + c / cz)
                if z < depth[y, x]:
                    depth[y, x] = z
                    if colors.size:
                        for k in range(3):
                            image[y, x, k] = min(
                                255.0,
                                max(
                                    0.0,
                                    z
                                    * (
                                        a / az * colors[ia, k]
                                        + b / bz * colors[ib, k]
                                        + c / cz * colors[ic, k]
                                    ),
                                ),
                            )


def scan_depth(screen, size, *, world=None, plane=None):
    """Triangulate visible scan samples. Reject depth jumps and long screen edges."""
    w, h = size
    zbuf = np.full((h, w), np.inf, "f4")
    use = (
        (screen[:, 2] > 0.25)
        & (screen[:, 0] >= -4)
        & (screen[:, 0] < w + 4)
        & (screen[:, 1] >= -4)
        & (screen[:, 1] < h + 4)
    )
    samples = screen[use]
    if not len(samples):
        return zbuf
    bins = np.floor((samples[:, :2] + 4) / 4).astype(int)
    bins = bins[:, 1] * ((w + 11) // 4) + bins[:, 0]
    order = np.argsort(samples[:, 2], kind="stable")
    _, keep = np.unique(bins[order], return_index=True)
    vertices = np.ascontiguousarray(samples[order[keep]], dtype="f4")
    if len(vertices) >= 3:
        try:
            faces = Delaunay(vertices[:, :2]).simplices
        except QhullError:
            faces = np.empty((0, 3), dtype="i4")
        corners = vertices[faces]
        extent = np.ptp(corners, axis=1)
        good = (
            (extent[:, 0] < w * 0.05)
            & (extent[:, 1] < w * 0.05)
            & (extent[:, 2] < 0.6 + 0.09 * corners[:, :, 2].min(axis=1))
        )
        if world is not None and plane is not None:
            # Screen-space neighbours can be metres apart along the original
            # rays. Keep sloping pavement and vertical walls, but reject a
            # curtain from an elevated return to a distant road or background.
            xyz = world[use][order[keep]]
            height = xyz[:, 2] - xyz[:, :2] @ plane[:2] - plane[2]
            distance = np.linalg.norm(xyz, axis=1)
            for u, v in ((0, 1), (1, 2), (2, 0)):
                i, j = faces[:, u], faces[:, v]
                horizontal = np.linalg.norm(xyz[i, :2] - xyz[j, :2], axis=1)
                radial = abs(distance[i] - distance[j])
                near_road = np.minimum(height[i], height[j]) < 0.14
                raised = np.maximum(height[i], height[j]) > 0.33
                good &= ~(near_road & raised & (horizontal > 0.45) & (radial > 0.35))
                tangent_sq = np.maximum(
                    0, horizontal**2 + (xyz[i, 2] - xyz[j, 2])**2 - radial**2
                )
                radial_limit = (
                    0.28 + 0.012 * np.minimum(distance[i], distance[j])
                    + 3 * np.sqrt(tangent_sq)
                )
                good &= ~(raised & (radial > radial_limit))
        rasterize(
            vertices,
            faces[good],
            np.empty((0, 3), "f4"),
            zbuf,
            np.empty((0, 0, 3), "u1"),
        )
    pixel = np.rint(samples[:, :2]).astype(int)
    valid = (
        (pixel[:, 0] >= 0) & (pixel[:, 0] < w) & (pixel[:, 1] >= 0) & (pixel[:, 1] < h)
    )
    np.minimum.at(zbuf, (pixel[valid, 1], pixel[valid, 0]), samples[valid, 2])
    return zbuf


def road_plane(points):
    """Fit nearby road height using the lower surface in metre-wide cells."""
    good = (
        (abs(points[:, 0]) < 16) & (abs(points[:, 1]) < 7) & (abs(points[:, 2]) < 0.65)
    )
    near = points[good]
    if len(near) < 80:
        return None
    cell = np.floor(near[:, :2]).astype(int)
    cell_id = (cell[:, 0] + 16) * 16 + cell[:, 1] + 7
    order = np.argsort(near[:, 2])
    _, keep = np.unique(cell_id[order], return_index=True)
    surface = near[order[keep]]
    if len(surface) < 18 or np.ptp(surface[:, 0]) < 4 or np.ptp(surface[:, 1]) < 3:
        return None
    a = np.column_stack([surface[:, :2], np.ones(len(surface))])
    mask = np.ones(len(surface), bool)
    for _ in range(3):
        if mask.sum() < 12:
            return None
        plane = np.linalg.lstsq(a[mask], surface[mask, 2], rcond=None)[0]
        mask = abs(a @ plane - surface[:, 2]) < 0.14
    return plane if np.linalg.norm(plane[:2]) < 0.25 else None


def draw_vehicle(project, eye, zbuf, image, light_map=None):
    v, n, faces, material = vehicle_mesh()
    view = eye - v
    view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-8)
    ndv = np.clip((n * view).sum(axis=1), 0, 1)
    reflection = 2 * ndv[:, None] * n - view
    light = (
        0.58
        + 0.18 * np.clip(n[:, 2], 0, 1)
        + 0.28 * np.maximum(0, n @ [-0.42, 0.35, 0.80])
    )
    colors = PALETTE[material] * light[:, None]
    height = reflection[:, 2]
    sky = np.clip((height + 0.13) * 2.6, 0, 1)
    if light_map is None:
        env = np.array([48, 59, 63]) + sky[:, None] * np.array([140, 150, 151])
    else:
        u = (
            (np.arctan2(reflection[:, 1], reflection[:, 0]) + np.pi)
            / (2 * np.pi)
            * (light_map.shape[1] - 1)
        )
        vcoord = np.clip((np.arcsin(np.clip(height, -1, 1)) + 0.38) / 0.8, 0, 1) * (
            light_map.shape[0] - 1
        )
        env = light_map[np.rint(vcoord).astype(int), np.rint(u).astype(int)]
        env = env * (1 - 0.36 * sky[:, None]) + 0.36 * sky[:, None] * [194, 211, 214]
    gloss = np.where(
        material == GLASS,
        0.20 + 0.50 * (1 - ndv) ** 3,
        np.where(
            material == PAINT, 0.12 + 0.19 * (1 - ndv) ** 3, 0.05 * (material == ALLOY)
        ),
    )
    colors = colors * (1 - gloss[:, None]) + env * gloss[:, None]
    clearcoat = np.exp(-(((height - 0.48) / 0.085) ** 2)) * np.isin(
        material, [PAINT, GLASS, ALLOY]
    )
    colors += clearcoat[:, None] * [16, 19, 18]
    colors[material == TAILLAMP] += [62, 8, 4]
    colors[material == HEADLAMP] += [30, 32, 30]
    rasterize(project(v), faces, colors.astype("f4"), zbuf, image)
