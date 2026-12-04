"""Match fine asphalt contrast in camera-blind pavement for display."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
)


@lru_cache(maxsize=1)
def _noise_fields():
    rng = np.random.default_rng(7357)
    return tuple(rng.standard_normal((384, 384), dtype="f4") for _ in range(2))


def _spread(values, mask):
    low, high = np.percentile(values[mask], [25, 75])
    return (high - low) / 1.349


def add_pavement_grain(scene, xy, on_road, weights, image):
    """Add world-anchored display grain in place. image is a float RGB render."""
    height, width = weights.shape
    plane = scene.plane
    if plane is None or not scene.history or min(height, width) < 5:
        return image
    radius = np.hypot(xy[..., 0] - 1.2, xy[..., 1])
    missing = on_road & (weights == 0) & (radius < 15.5)
    if np.count_nonzero(missing) < 130:
        return image
    # Estimate only fine contrast from observed pavement. Reject stripes and edges.
    donor = (
        on_road
        & (weights > 0.16)
        & (xy[..., 0] > -6)
        & (xy[..., 0] < 3.5)
        & (abs(xy[..., 1]) > 1.35)
        & (abs(xy[..., 1]) < 5.7)
    )
    if np.count_nonzero(donor) < 250:
        return image
    light = image.mean(axis=2, dtype="f4")
    small = gaussian_filter(light, 1.2)
    broad = gaussian_filter(light, 4)
    donor = (
        binary_erosion(donor, iterations=2)
        & (abs(small - broad) < 6)
        & (light > 35)
        & (light < 186)
    )
    if np.count_nonzero(donor) < 250:
        return image
    fine_spread = np.clip(_spread(light - small, donor), 0, 8.5)
    coarse_spread = np.clip(_spread(small - broad, donor), 0, 5)
    y, x = np.where(missing)
    region = np.s_[
        max(0, y.min() - 8) : min(height, y.max() + 9),
        max(0, x.min() - 8) : min(width, x.max() + 9),
    ]
    active = missing[region]
    distance = distance_transform_edt(np.pad(active, 1))[1:-1, 1:-1]
    core = (distance > 5) & (radius[region] < 10)
    if np.count_nonzero(core) < 80:
        return image

    # Keep the absolute map translation in double precision until it is reduced
    # modulo each noise field's period. This preserves millimetres in UTM maps.
    entry, past_from_current = scene.history[-1]
    pose = (entry.pose * past_from_current).as_matrix()
    px, py = np.moveaxis(xy[region], -1, 0).astype("f4", copy=False)
    z = plane[0] * px + plane[1] * py + plane[2]
    relative_x = np.asarray(
        pose[0, 0] * px + pose[0, 1] * py + pose[0, 2] * z, dtype="f4"
    )
    relative_y = np.asarray(
        pose[1, 0] * px + pose[1, 1] * py + pose[1, 2] * z, dtype="f4"
    )
    dy_x, dx_x = np.gradient(relative_x)
    dy_y, dx_y = np.gradient(relative_y)
    fine_field, coarse_field = _noise_fields()

    def sample(field, spacing, x_offset=0, y_offset=0):
        origin = np.remainder(pose[:2, 3], spacing * field.shape[0])
        x = relative_x + np.float32(origin[0]) + x_offset * dx_x + y_offset * dy_x
        y = relative_y + np.float32(origin[1]) + x_offset * dx_y + y_offset * dy_y
        return map_coordinates(
            field,
            (x / spacing, y / spacing),
            order=1,
            mode="grid-wrap",
            prefilter=False,
        )

    # Approximate footprint integration to reduce shimmer at subpixel scale.
    fine = np.zeros_like(relative_x)
    for x_offset, y_offset in (
        (-0.25, -0.25),
        (0.25, -0.25),
        (-0.25, 0.25),
        (0.25, 0.25),
    ):
        fine += 0.25 * sample(fine_field, 0.025, x_offset, y_offset)
    fine -= gaussian_filter(fine, 1.2)
    coarse = sample(coarse_field, 0.085)
    coarse = gaussian_filter(coarse, 1.2) - gaussian_filter(coarse, 4)
    detail = fine * (fine_spread / max(_spread(fine, core), 0.15))
    detail += coarse * (coarse_spread / max(_spread(coarse, core), 0.1))
    fade = np.clip(distance / 4, 0, 1) * np.clip((15.5 - radius[region]) / 2, 0, 1)
    # Assign just the blind pixels, leaving every measured RGB sample untouched.
    image[region][active] += (np.clip(detail[active], -23, 23) * fade[active])[:, None]
    return image
