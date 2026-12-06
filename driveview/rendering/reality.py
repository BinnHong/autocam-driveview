"""Single-frame sensor fusion and virtual camera, in metres (forward, left, up)."""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
    maximum_filter,
    minimum_filter,
)
from scipy.spatial import cKDTree

from driveview.rendering.evidence import EGO, LIDAR, MATTE, NEAR_COMPLETED, PHOTO, ROAD_PHOTO
from driveview.enhancement.completion import complete_image
from driveview.rendering.surfaces import draw_vehicle, road_plane, scan_depth

VISIBILITY_CELL = 12  # Native camera pixels per LiDAR range cell.

@dataclass
class Camera:
    image: np.ndarray
    model: object  # pixel2ray and ray2pixel, in calibrated image coordinates
    camera_to_ego: object  # scipy RigidTransform at the exposure time
    name: str = ""


@dataclass
class Scene:
    timestamp_us: int
    xyz: np.ndarray
    rgb: np.ndarray
    returns: int
    textured: int
    cameras: tuple = ()
    visibility: tuple = ()
    plane: np.ndarray | None = None
    driving: object | None = None
    history: tuple = ()
    vehicle_points: dict = field(default_factory=dict)


def reconstruct(timestamp_us, xyz, intensity, cameras):
    """Consume one motion-compensated scan and its available camera exposures."""
    xyz = np.asarray(xyz, dtype=np.float32)
    intensity = np.asarray(intensity, dtype=np.uint8).reshape(-1)
    if xyz.shape != (len(intensity), 3):
        raise ValueError("Expected one intensity per XYZ return")
    valid = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) < 100)
    xyz, intensity = xyz[valid], intensity[valid]
    gray = (50 + 170 * np.sqrt(intensity / 255)).astype(np.uint8)
    colors = np.repeat(gray[:, None], 3, axis=1)
    best_angle = np.full(len(xyz), -1.0)
    surfaces, textures = [], []
    cameras = tuple(cameras)
    visibility = []
    plane = road_plane(xyz) if cameras else None
    for camera in cameras:
        model, image = camera.model, camera.image
        h, w = image.shape[:2]
        visibility.append(None)
        if image.shape != (model.height, model.width, 3) or image.dtype != np.uint8:
            raise ValueError("RGB image must match the native calibration dimensions")
        local = camera.camera_to_ego.inv().apply(xyz)
        ids = np.flatnonzero(local[:, 2] > 0.2)
        if not len(ids):
            continue
        rays = local[ids]
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = model.ray2pixel(rays)
        axial = (rays[:, :2] == 0).all(axis=1)
        if axial.any() and hasattr(model, "principal_point"):
            uv[axial] = model.principal_point
        inside = (uv >= 0).all(axis=1) & (uv[:, 0] < w - 0.5) & (uv[:, 1] < h - 0.5)
        ids, uv = ids[inside], uv[inside]
        if not len(ids):
            continue
        # Keep the front surface in each small image cell at occlusion boundaries.
        cell = 4
        cols = (w + cell - 1) // cell
        bins = (uv[:, 1] // cell).astype(int) * cols + (uv[:, 0] // cell).astype(int)
        nearest = np.full(cols * ((h + cell - 1) // cell), np.inf)
        ranges = np.linalg.norm(local[ids], axis=1)
        np.minimum.at(nearest, bins, ranges)
        visible = ranges <= nearest[bins] * 1.04 + 0.15
        ids, uv, ranges = ids[visible], uv[visible], ranges[visible]
        coarse = np.full(
            ((h + VISIBILITY_CELL - 1) // VISIBILITY_CELL, (w + VISIBILITY_CELL - 1) // VISIBILITY_CELL),
            np.inf, "f4",
        )
        ij = (uv / VISIBILITY_CELL).astype(int)
        np.minimum.at(coarse, (ij[:, 1], ij[:, 0]), ranges)
        visibility[-1] = coarse
        score = local[ids, 2] / ranges
        better = score > best_angle[ids]
        u, v = np.rint(uv[better]).astype(int).T
        colors[ids[better]] = image[v, u]
        best_angle[ids[better]] = score[better]

        # Sample photo texture only where nearby LiDAR rays agree on distance.
        if len(uv) < 3:
            continue
        step = max(2, w // 600)
        y, x = np.mgrid[0:h:step, 0:w:step]
        pixels = np.column_stack([x.ravel(), y.ravel()])
        radius = max(6, w * 0.012)
        dist, indices = cKDTree(uv).query(pixels, k=3, distance_upper_bound=radius)
        nearby = np.isfinite(dist[:, 2])
        dist, pixels = dist[nearby], pixels[nearby]
        depths = ranges[indices[nearby]]
        supported = (dist[:, 2] < max(6, w * 0.012)) & (
            np.ptp(depths, axis=1) < 0.4 + 0.06 * depths[:, 0]
        )
        pixels = pixels[supported]
        if not len(pixels):
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            directions = model.pixel2ray(pixels)
        if hasattr(model, "principal_point"):
            directions[(pixels == model.principal_point).all(axis=1)] = [0, 0, 1]
        weights = 1 / np.maximum(0.1, dist[supported])
        depth = (depths[supported] * weights).sum(axis=1) / weights.sum(axis=1)
        good = np.isfinite(directions).all(axis=1)
        surfaces.append(
            camera.camera_to_ego.apply(directions[good] * depth[good, None])
        )
        textures.append(image[pixels[good, 1], pixels[good, 0]])
    return Scene(
        int(timestamp_us),
        np.vstack([xyz, *surfaces]).astype("f4"),
        np.vstack([colors, *textures]),
        len(xyz),
        int((best_angle >= 0).sum()),
        cameras,
        tuple(visibility),
        plane,
    )


def _point_layer(scene, project, size, measured_only, *, spread=True):
    w, h = size
    count = scene.returns if measured_only else len(scene.xyz)
    screen = project(scene.xyz[:count])
    ids = np.flatnonzero(
        (screen[:, 2] > 0.25)
        & (screen[:, 0] >= 0)
        & (screen[:, 0] < w - 0.5)
        & (screen[:, 1] >= 0)
        & (screen[:, 1] < h - 0.5)
    )
    xy = np.rint(screen[ids, :2]).astype(int)
    order = np.argsort(screen[ids, 2], kind="stable")
    ranks = np.full((h, w), len(ids), dtype="i4")
    np.minimum.at(ranks, (xy[order, 1], xy[order, 0]), np.arange(len(ids), dtype="i4"))
    if spread:
        ranks = minimum_filter(ranks, size=3)
    colors = np.vstack([scene.rgb[ids[order]], [35, 42, 48]]).astype("u1")
    depths = np.append(screen[ids[order], 2], np.inf).astype("f4")
    return colors[ranks], depths[ranks]


def _photograph(
    camera, visibility, positions, measured, *,
    historical=False, angle_power=10, confirm_depth=False, road_support=None,
):
    """Sample a calibrated photograph and give reliable, central pixels more weight."""
    local = camera.camera_to_ego.inv().apply(positions)
    ids = np.flatnonzero(local[:, 2] > 0.1)
    if not len(ids):
        return ids, np.empty(0), np.empty((0, 3))
    rays = local[ids]
    with np.errstate(invalid="ignore", divide="ignore"):
        uv = camera.model.ray2pixel(rays)
    if hasattr(camera.model, "principal_point"):
        uv[(rays[:, :2] == 0).all(axis=1)] = camera.model.principal_point
    h, w = camera.image.shape[:2]
    good = (uv >= 0).all(axis=1) & (uv[:, 0] < w - 1) & (uv[:, 1] < h - 1)
    ids, uv, rays = ids[good], uv[good], rays[good]
    i = uv.astype(int)
    x, y = i.T
    blend = uv - i
    dx, dy = blend[:, 0, None], blend[:, 1, None]
    photo = camera.image
    sampled = ((1 - dx) * photo[y, x] + dx * photo[y, x + 1]) * (1 - dy) + (
        (1 - dx) * photo[y + 1, x] + dx * photo[y + 1, x + 1]
    ) * dy
    ranges = np.linalg.norm(rays, axis=1)
    weight = (rays[:, 2] / ranges) ** angle_power
    edge = np.minimum.reduce([uv[:, 0], w - 1 - uv[:, 0], uv[:, 1], h - 1 - uv[:, 1]])
    weight *= np.clip(edge / (0.035 * h), 0, 1)
    # In body-mounted views the bottom of the image often shows the hood/windscreen.
    axis = camera.camera_to_ego.rotation.apply([0.0, 0.0, 1.0])
    bottom = 0.98
    if camera.name == "camera_front_wide_120fov":
        # The wide PAI camera sees the recording car's hood at the foot of
        # its frame. Painting that strip onto the road repeats the hood over time.
        bottom = .697 + .045 * abs(2 * uv[:, 0] / w - 1) ** 1.4
    elif axis[0] > .8 and "tele" not in camera.name:
        bottom = .765 + .12 * abs(2 * uv[:, 0] / w - 1) ** 1.7
    if axis[0] < -0.65 and abs(camera.camera_to_ego.translation[1]) > 0.55:
        side = (
            uv[:, 0] / w
            if camera.camera_to_ego.translation[1] > 0
            else 1 - uv[:, 0] / w
        )
        weight *= np.clip((side - 0.13) / 0.1, 0, 1)
    weight *= np.clip((h * bottom - uv[:, 1]) / (h * 0.07), 0, 1)
    # A point behind a nearer return in the source image has no trustworthy texture there.
    if confirm_depth and visibility is None:
        weight[:] = 0
    if visibility is not None:
        front = visibility[y // VISIBILITY_CELL, x // VISIBILITY_CELL]
        if road_support is not None:
            hidden = ~road_support.accepts(x, y, sampled)
            hidden |= np.isfinite(front) & (abs(front - ranges) > 0.40 + 0.06 * ranges)
        elif confirm_depth:
            hidden = ~np.isfinite(front) | (abs(front - ranges) > 0.35 + 0.05 * ranges)
        elif historical:
            hidden = ~np.isfinite(front) | (front * 1.06 + .35 < ranges)
        else:
            # Coarse source cells mix surfaces at silhouettes. Allow more
            # tolerance when current target depth has LiDAR support.
            tolerance = np.where(measured[ids], 1.2 + .18 * front, .65 + .11 * front)
            hidden = front + tolerance < ranges
        weight[hidden] = 0
    return ids, weight, sampled


@dataclass
class PhotoProjection:
    """Geometry and calibrated RGB evidence before display completion."""

    surfaces: np.ndarray
    depth: np.ndarray
    ground: np.ndarray
    distance: np.ndarray
    world: np.ndarray
    weight: np.ndarray
    rgb: np.ndarray
    road_photo: np.ndarray | None = None


def project_photos(scene, project, rays, eye, *, observed=False, camera_road=False):
    """Project current and causal historical photographs onto a calibrated view."""
    if camera_road and not observed:
        raise ValueError("Camera road requires an observed base")
    h, w = rays.shape[:2]
    xyz = scene.xyz[: scene.returns]
    # Some roof LiDAR returns hit the sensing vehicle itself. The display has its own ego mesh.
    own = (
        (xyz[:, 0] > -2.1)
        & (xyz[:, 0] < 4.25)
        & (abs(xyz[:, 1]) < 1.13)
        & (xyz[:, 2] > 0.12)
        & (xyz[:, 2] < 2.1)
    )
    surfaces = xyz[~own]
    depth = scan_depth(project(surfaces), (w, h), world=surfaces, plane=scene.plane)
    measured = np.isfinite(depth)
    if scene.plane is None:
        ground = np.full((h, w), np.inf)
    else:
        a, b, c = scene.plane
        slope = rays[:, :, 2] - a * rays[:, :, 0] - b * rays[:, :, 1]
        ground = np.full((h, w), np.inf)
        np.divide(
            a * eye[0] + b * eye[1] + c - eye[2],
            slope,
            out=ground,
            where=slope < -0.008,
        )
        ground[ground < 0.25] = np.inf
    # Outside measured triangles, reproject the current photographs onto a local
    # road plane and a distant shell. Neither proxy is added to the measured scan.
    raised = xyz[(xyz[:, 2] > 0.4) & (xyz[:, 2] < 3.8) & (~own)]
    radius = np.hypot(raised[:, 0], raised[:, 1])
    length = (
        np.clip(np.percentile(radius, 55), 25.0, 65.0) if len(radius) > 30 else 65.0
    )
    width = length * 0.60
    # Ray / elliptical cylinder intersection in the ego coordinate frame.
    a = (rays[:, :, 0] / length) ** 2 + (rays[:, :, 1] / width) ** 2
    b = eye[0] * rays[:, :, 0] / length**2 + eye[1] * rays[:, :, 1] / width**2
    c = (eye[0] / length) ** 2 + (eye[1] / width) ** 2 - 1
    envelope = (-b + np.sqrt(np.maximum(0, b * b - a * c))) / np.maximum(a, 1e-8)
    distance = np.where(measured, depth, np.minimum(ground, envelope))
    world = (eye + rays * distance[:, :, None]).reshape(-1, 3)
    total = np.zeros(h * w, "f4")
    rgb = np.zeros((h * w, 3), "f4")
    # For observed output a proxy plane or distant shell alone cannot support RGB.
    eligible = np.flatnonzero(measured) if observed else None
    positions = world[eligible] if observed else world
    for camera, visibility in zip(scene.cameras, scene.visibility):
        ids, weight, sampled = _photograph(
            camera, visibility, positions, None if observed else measured.ravel(), confirm_depth=observed
        )
        if observed:
            # Use a single depth-confirmed exposure. Mixing moving silhouettes
            # photographed at different times can draw the same vehicle twice.
            ids = eligible[ids]
            better = (weight > 0.015) & (weight > total[ids])
            ids, weight = ids[better], weight[better]
            rgb[ids] = sampled[better] * weight[:, None]
            total[ids] = weight
        else:
            rgb[ids] += sampled * weight[:, None]
            total[ids] += weight
    if scene.history and scene.plane is not None:
        from driveview.rendering.multiview import add_road_photographs

        road_candidates = None
        if observed:
            # A small scan gap may borrow a real historical road observation
            # only next to current measured pavement, away from nearer silhouettes.
            near_depth = minimum_filter(depth, size=7)
            road = np.isfinite(ground) & measured
            road[road] = abs(depth[road] - ground[road]) < 0.35 + 0.01 * ground[road]
            near_road = maximum_filter(road, size=9)
            road_candidates = (total.reshape(h, w) == 0) & (road | (
                ~measured & near_road & (distance == ground)
                & (near_depth + 0.35 + 0.03 * distance >= distance)
            ))
        add_road_photographs(scene, world, distance, ground, total, rgb, eligible_road=road_candidates)
    road_photo = None
    if camera_road:
        from driveview.rendering.road_photos import add_camera_road

        road_photo = add_camera_road(scene, surfaces, world, depth, ground, distance, total, rgb)
    total = total.reshape(h, w)
    rgb = rgb.reshape(h, w, 3) / np.maximum(total[:, :, None], 1e-8)
    return PhotoProjection(surfaces, depth, ground, distance, world, total, rgb, road_photo)


def _photo_layer(scene, project, rays, eye, points_rgb, points_depth):
    h, w = points_depth.shape
    photo = project_photos(scene, project, rays, eye)
    surfaces, depth, ground = photo.surfaces, photo.depth, photo.ground
    distance, world, total, rgb = photo.distance, photo.world, photo.weight, photo.rgb
    measured = np.isfinite(depth)
    # Respect uncovered directions, including single-camera and LiDAR-only inputs.
    result = np.where((total > 0.00001)[:, :, None], rgb, points_rgb).astype("f4")

    if scene.plane is not None:
        # In the near-field camera blind spot, extend only the low-frequency colour of
        # adjacent observed pavement. Markings and objects still require observations.
        xy = world[:, :2].reshape(h, w, 2)
        radius = np.hypot(xy[:, :, 0] - 1.2, xy[:, :, 1])
        on_road = (ground < 90) & (
            (abs(distance - ground) < 0.38 + 0.025 * distance)
            | ((~measured) & (radius < 12))
        )
        pavement = on_road & (radius < 17) & (total > 0.015)
        if pavement.sum() > 120:
            # Interpolate pavement tone from multiple sides of the blind area.
            # Work at low resolution so markings do not propagate under the car.
            confidence = np.clip(total / 0.16, 0, 1)
            road_weight = (on_road * confidence)[::8, ::8]
            down = rgb[::8, ::8] * road_weight[:, :, None]
            weights = gaussian_filter(road_weight, 1.8)
            color = gaussian_filter(down, (1.8, 1.8, 0)) / np.maximum(
                weights[:, :, None], 1e-6
            )
            filled = weights > 0.12
            if filled.any():
                nearest = distance_transform_edt(
                    ~filled, return_distances=False, return_indices=True
                )
                smooth = gaussian_filter(color[tuple(nearest)], (3.0, 3.0, 0))
                yy, xx = np.mgrid[:h, :w] / 8.0
                fill = np.stack(
                    [
                        map_coordinates(
                            smooth[:, :, k], [yy, xx], order=1, mode="nearest"
                        )
                        for k in range(3)
                    ],
                    axis=2,
                )
                # The grain is a deterministic display treatment in ground coordinates.
                grain = (
                    1.6
                    * np.sin(xy[:, :, 0] * 70 + xy[:, :, 1] * 51)
                    * np.cos(xy[:, :, 1] * 94 - xy[:, :, 0] * 15)
                )
                fill += grain[:, :, None]
                blend = (1 - confidence) * on_road * np.clip((16 - radius) / 4, 0, 1)
                result = result * (1 - blend[:, :, None]) + fill * blend[:, :, None]
        from driveview.rendering.pavement import add_pavement_grain
        from driveview.rendering.road_paint import fill_stop_bar

        result = add_pavement_grain(scene, xy, on_road, total, result)
        result = fill_stop_bar(scene, xy, on_road, total, result, surfaces)
        # Soft contact shadow on the local road, oriented with the ego vehicle.
        dx = np.maximum(abs(xy[:, :, 0] - 1.22) - 1.63, 0)
        dy = np.maximum(abs(xy[:, :, 1]) - 0.67, 0)
        shadow = 0.42 * np.exp(-((dx / 0.70) ** 2 + (dy / 0.42) ** 2)) * on_road
        result *= 1 - shadow[:, :, None]

    color_ok = total > 0.002
    if scene.plane is not None and measured.any():
        gap = distance_transform_edt(~measured)
        # Distant areas with no neighbouring returns can use the current camera
        # panorama. At depth silhouettes, let the display repair missing texture.
        horizon = (gap > 28) & (ground > 65) & color_ok
        near_road = (radius < 12) & on_road
        supported = (measured & color_ok) | near_road | horizon
        result = complete_image(result, ~supported)
    return np.clip(result, 0, 255).astype("u1"), depth


DEFAULT_NEAR_RADIUS = 12.0
EGO_CENTER_X = 1.26
DEFAULT_ELEVATION = 17.0
D_ELEVATION = 29.51667087056876  # Downward pitch of the selected D-H4 photograph.


def d_view_eye(scene, yaw, elevation):
    """Orbit from D, 7.60 m behind the rear bumper and 6.80 m above the local road."""
    rear_x = -8.64
    ground_z = 0 if scene.plane is None else rear_x * scene.plane[0] + scene.plane[2]
    azimuth, pitch, base_pitch = np.deg2rad([yaw, elevation, D_ELEVATION])
    centre_x = EGO_CENTER_X
    radius = (centre_x - rear_x) / np.cos(base_pitch)
    horizontal = radius * np.cos(pitch)
    return (
        centre_x - horizontal * np.cos(azimuth),
        -horizontal * np.sin(azimuth),
        6.80 + ground_z + radius * (np.sin(pitch) - np.sin(base_pitch)),
    )


def _environment_light(cameras):
    angles = np.linspace(-np.pi, np.pi, 181)
    heights = np.linspace(-0.38, 0.42, 33)
    lon, lat = np.meshgrid(angles, heights)
    directions = np.stack(
        [np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)], axis=-1
    )
    positions = directions.reshape(-1, 3) * 1000
    rgb = np.zeros_like(positions)
    total = np.zeros(len(positions))
    for camera in cameras:
        ids, weights, samples = _photograph(camera, None, positions, None)
        rgb[ids] += weights[:, None] * samples
        total[ids] += weights
    backdrop = np.array([121, 137, 148])
    rgb = (rgb + 0.03 * backdrop) / (total[:, None] + 0.03)
    return gaussian_filter(rgb.reshape(*lon.shape, 3), (1.4, 1.2, 0))


def near_field(eye, rays, depth, ground, radius):
    """Classify by horizontal distance to the ego center, using the ground only in depth gaps."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Near radius must be a positive finite distance in metres")
    distance = np.where(np.isfinite(depth), depth, ground)
    valid = np.isfinite(distance) & (distance > 0)
    near = np.zeros(distance.shape, dtype=bool)
    relative_eye = eye[:2] - np.array([EGO_CENTER_X, 0.0])
    xy = relative_eye + rays[valid, :2] * distance[valid, None]
    near[valid] = np.hypot(xy[:, 0], xy[:, 1]) <= radius
    return near


def completed_layer(scene, project, rays, eye, size):
    image, depth = _point_layer(scene, project, size, measured_only=False)
    if scene.cameras and scene.returns >= 40:
        image, depth = _photo_layer(scene, project, rays, eye, image, depth)
        if scene.vehicle_points:
            from driveview.rendering.vehicle_surfaces import paint_vehicle_surfaces

            paint_vehicle_surfaces(scene, project, rays, eye, image, depth)
    return image, depth


def render(
    scene, yaw=0.0, elevation=DEFAULT_ELEVATION, size=(960, 600), style="hybrid",
    *, eye_position=None, return_evidence=False, near_radius=DEFAULT_NEAR_RADIUS, return_completion=False,
):
    """Render a virtual view, optionally positioning the eye in ego coordinates."""
    hybrid = style == "hybrid"
    if return_completion and not (hybrid and return_evidence):
        raise ValueError("Completion export requires a hybrid evidence mask")
    if hybrid and (not np.isfinite(near_radius) or near_radius <= 0):
        raise ValueError("Near radius must be a positive finite distance in metres")
    if return_evidence and style not in ("hybrid", "road", "observed"):
        raise ValueError("Evidence labels require hybrid, road, or observed mode")
    if eye_position is not None and style not in ("hybrid", "road", "observed", "photo", "points"):
        raise ValueError("Explicit camera position requires a photo or point view")
    if style == "scan":
        from driveview.rendering.sensor_views import render_scan

        return render_scan(scene.xyz[:scene.returns], scene.plane, scene.driving, yaw, elevation, size)
    if style == "camera":
        from driveview.rendering.sensor_views import render_camera

        return render_camera(scene.cameras, scene.plane, scene.driving, size)
    if style == "driving":
        from driveview.rendering.driving import render_driving

        if scene.driving is None:
            raise ValueError("No driving perception for this frame")
        return render_driving(scene.driving, yaw, elevation, size)
    yaw, pitch = np.deg2rad([yaw, elevation])
    forward = np.array(
        [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    )
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    up = np.cross(right, forward)
    eye = (
        np.array([3.4, 0.0, 0.82]) - 9.1 * forward
        if eye_position is None
        else np.asarray(eye_position, dtype=float)
    )
    if eye.shape != (3,) or not np.isfinite(eye).all():
        raise ValueError("Camera position must contain three finite ego coordinates")
    w, h = size
    focal = 0.64 * w

    def project(points):
        local = points - eye
        z = local @ forward
        safe = np.where(abs(z) > 1e-6, z, 1e-6)
        return np.column_stack(
            [
                w * 0.5 + focal * (local @ right) / safe,
                h * 0.53 - focal * (local @ up) / safe,
                z,
            ]
        ).astype("f4")

    if style not in ("hybrid", "road", "observed", "photo", "points"):
        raise ValueError("Unknown render style")
    rays = None
    if scene.cameras and style != "points":
        y, x = np.ogrid[:h, :w]
        rays = (
            forward
            + (x - w * 0.5)[:, :, None] * right / focal
            - (y - h * 0.53)[:, :, None] * up / focal
        )
    light = _environment_light(scene.cameras) if scene.cameras else None
    completion = None
    if style == "points":
        image, depth = _point_layer(scene, project, size, measured_only=True)
    elif style == "photo":
        image, depth = completed_layer(scene, project, rays, eye, size)
    else:
        image = np.full((h, w, 3), 0 if hybrid else MATTE, dtype="u1")
        labels = np.zeros((h, w), dtype="u1")
        if not scene.cameras:
            points, depth = _point_layer(scene, project, size, measured_only=True, spread=False)
            hits = np.isfinite(depth)
            image[hits] = points[hits]
            labels[hits] = LIDAR
        else:
            photo = project_photos(scene, project, rays, eye, observed=True, camera_road=style != "observed")
            confirmed = photo.weight > 0.015
            image[confirmed] = np.rint(photo.rgb[confirmed]).clip(0, 255).astype("u1")
            labels[confirmed] = PHOTO
            if photo.road_photo is not None:
                labels[photo.road_photo] = ROAD_PHOTO
            depth = np.where(confirmed, photo.distance, photo.depth).astype("f4")
            if hybrid:
                appearance, surface_depth = completed_layer(scene, project, rays, eye, size)
                near = near_field(eye, rays, surface_depth, photo.ground, near_radius)
                image[near] = appearance[near]
                depth[near] = surface_depth[near]
                labels[near] = NEAR_COMPLETED
                if return_completion:
                    # Fixer must see the same full scene as the original completed render.
                    draw_vehicle(project, eye, surface_depth, appearance, light)
                    completion = Image.fromarray(appearance)
    before_ego = depth.copy() if return_evidence else None
    draw_vehicle(project, eye, depth, image, light)
    result = Image.fromarray(image)
    if return_evidence:
        labels[depth < before_ego] = EGO
        if return_completion:
            return result, labels, result if completion is None else completion
        return result, labels
    return result
