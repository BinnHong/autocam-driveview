"""Project observed vehicle returns from a short, causal sequence of scans."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree

from driveview.rendering.surfaces import rasterize


def observed_vehicle_points(scene):
    driving = scene.driving
    current_ids = getattr(driving, "observed_vehicle_ids", ())
    if not current_ids or scene.plane is None:
        return {}
    xyz = scene.xyz[: scene.returns]
    height = xyz[:, 2] - xyz[:, :2] @ scene.plane[:2] - scene.plane[2]
    own = (xyz[:, 0] > -2.1) & (xyz[:, 0] < 4.25) & (abs(xyz[:, 1]) < 1.13)
    raised = xyz[(height > 0.36) & (height < 4.5) & ~own]
    groups = {}
    for number, obj in driving.objects:
        if number not in current_ids:
            continue
        # The detection supplies the search area. Voxel centroids are used only
        # for connectivity; the points returned for rendering are the raw hits.
        bound = 0.5 * np.hypot(obj.length, obj.width) + 1.2
        points = raised[(abs(raised[:, :2] - obj.xy) <= bound).all(axis=1)]
        axis = np.array([np.cos(obj.angle), np.sin(obj.angle)])
        local = (points[:, :2] - obj.xy) @ np.column_stack((axis, [-axis[1], axis[0]]))
        points = points[
            (abs(local) < [0.5 * obj.length + 0.85, 0.5 * obj.width + 0.55]).all(axis=1)
        ]
        if len(points) < 10:
            continue
        cells, bins, counts = np.unique(
            np.floor(points / 0.14).astype("i4"),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        if len(cells) < 5:
            continue
        centres = np.column_stack(
            [np.bincount(bins, weights=v) / counts for v in points.T]
        )
        tree = cKDTree(centres)
        radius = 0.34 + 0.004 * np.linalg.norm(obj.xy)
        graph = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
        _, labels = connected_components(graph, directed=False)
        candidates = np.flatnonzero(np.bincount(labels) >= 5)
        if not len(candidates):
            continue
        # Prefer the component closest to the estimated centre of the visible body.
        z = (
            obj.xy @ scene.plane[:2]
            + scene.plane[2]
            + (1.6 if obj.kind != "car" else 0.9)
        )
        d = np.linalg.norm(centres - [*obj.xy, z], axis=1)
        group = min(candidates, key=lambda k: np.quantile(d[labels == k], 0.12))
        if d[labels == group].min() < 0.5 * obj.length + 0.3:
            groups[number] = points[labels[bins] == group]
    return groups


def accumulate_vehicle_points(number, current, scene):
    """Old scans must agree with current returns after ego motion compensation."""
    tree = cKDTree(current)
    radius = np.linalg.norm(np.median(current[:, :2], axis=0))
    scans = [current]
    for entry, old_from_current in scene.history[-4:]:
        if not 0 < scene.timestamp_us - entry.timestamp_us <= 420_000:
            continue
        previous = getattr(entry, "vehicle_points", {}).get(number)
        if previous is None:
            continue
        points = old_from_current.inv().apply(previous)
        distance = tree.query(points)[0]
        if np.median(distance) < 0.12 + 0.003 * radius:
            scans.append(points[distance < 0.21 + 0.005 * radius])
    return np.concatenate(scans) if len(scans) > 1 else current


def rasterize_vehicle_depth(points, project, depth):
    """Interpolate small triangles within one object, with a shared nearest-depth buffer."""
    height, width = depth.shape
    screen = project(points)
    visible = (
        (screen[:, 2] > 0.25)
        & (screen[:, 0] >= -4)
        & (screen[:, 0] < width + 4)
        & (screen[:, 1] >= -4)
        & (screen[:, 1] < height + 4)
    )
    points, screen = points[visible], screen[visible]
    if not len(points):
        return
    order = np.argsort(screen[:, 2], kind="stable")
    _, keep = np.unique(
        np.floor(screen[order, :2] / 1.4).astype("i4"), axis=0, return_index=True
    )
    points, screen = points[order[keep]], screen[order[keep]]
    uv = np.rint(screen[:, :2]).astype(int)
    x, y = uv.T
    ok = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    np.minimum.at(depth, (y[ok], x[ok]), screen[ok, 2])
    if len(points) < 3:
        return
    try:
        faces = Delaunay(screen[:, :2]).simplices
    except QhullError:
        return
    vertices = points[faces]
    ranges = np.linalg.norm(vertices, axis=2)
    near = ranges.min(axis=1)
    longest = np.linalg.norm(vertices - np.roll(vertices, 1, axis=1), axis=2).max(
        axis=1
    )
    good = (
        (longest < 0.34 + 0.011 * near)
        & (np.ptp(ranges, axis=1) < 0.25 + 0.008 * near)
        & (np.ptp(screen[faces, :2], axis=1).max(axis=1) < 14)
    )
    rasterize(
        screen, faces[good], np.empty((0, 3), "f4"), depth, np.empty((0, 0, 3), "u1")
    )


def paint_vehicle_surfaces(scene, project, rays, eye, image, depth):
    """Replace display pixels only on observed geometry with usable current photos."""
    from driveview.rendering.reality import _photograph

    groups = getattr(scene, "vehicle_points", {})
    if not groups:
        return
    measured = np.full_like(depth, np.inf)
    for number, current in groups.items():
        points = accumulate_vehicle_points(number, current, scene)
        rasterize_vehicle_depth(points, project, measured)
    y, x = np.where(np.isfinite(measured) & (measured <= depth + 0.40))
    if not len(x):
        return
    world = eye + rays[y, x] * measured[y, x, None]
    supported = np.ones(len(x), bool)
    rgb = np.zeros((len(x), 3))
    total = np.zeros(len(x))
    for camera, visibility in zip(scene.cameras, scene.visibility):
        ids, weight, sample = _photograph(camera, visibility, world, supported)
        rgb[ids] += sample * weight[:, None]
        total[ids] += weight
    ok = total > 0.015
    y, x = y[ok], x[ok]
    image[y, x] = np.clip(rgb[ok] / total[ok, None], 0, 255).astype("u1")
    depth[y, x] = measured[y, x]
