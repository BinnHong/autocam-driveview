"""Display-only interpolation between two measured transverse road-marking bands."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage


@dataclass
class Band:
    low_y: float
    high_y: float
    slope: float
    offset: float
    width: float
    contrast: np.ndarray

    def centre(self, y):
        return self.slope * y + self.offset


@dataclass
class Bridge:
    left: Band  # Lower y end, irrespective of the display orientation.
    right: Band

    def fraction(self, y):
        return np.clip(
            (y - self.left.high_y) / (self.right.low_y - self.left.high_y), 0, 1
        )

    def centre(self, y):
        left, right = self.left, self.right
        low, high = left.high_y, right.low_y
        t = self.fraction(y)
        # Hermite interpolation keeps the two endpoint tangents. Only shade [low, high].
        return (
            (1 + 2 * t) * (1 - t) ** 2 * left.centre(low)
            + t * (1 - t) ** 2 * (high - low) * left.slope
            + t * t * (3 - 2 * t) * right.centre(high)
            + t * t * (t - 1) * (high - low) * right.slope
        )


def observed_road_grid(scene):
    """Project original RGB from the current packet and its configured causal history."""
    from driveview.rendering.multiview import add_road_photographs
    from driveview.rendering.reality import _photograph

    a, b, c = scene.plane
    # Axes descend so the diagnostic image is forward-up and left-left.
    xs = np.arange(9.0, -6.0, -0.05)
    ys = np.arange(6.0, -6.0, -0.05)
    yy, xx = np.meshgrid(ys, xs)
    points = np.column_stack((xx.ravel(), yy.ravel(), (a * xx + b * yy + c).ravel()))
    weights = np.zeros(len(points))
    colours = np.zeros((len(points), 3))
    test_occlusion = np.ones(len(points), bool)
    for camera, visibility in zip(scene.cameras, scene.visibility):
        index, weight, rgb = _photograph(camera, visibility, points, test_occlusion)
        weights[index] += weight
        colours[index] += weight[:, None] * rgb
    if scene.history:
        # Coordinates were chosen on the ground by construction. Equality is all the history gate requires.
        on_plane = np.ones((1, len(points)))
        add_road_photographs(scene, points, on_plane, on_plane, weights, colours)
    colours /= np.maximum(weights[:, None], 1e-6)
    return xs, ys, weights.reshape(xx.shape), colours.reshape(*xx.shape, 3).astype("u1")


def fit_band(rows, cols, xs, ys, rgb, flank):
    cell_x, cell_y = abs(xs[1] - xs[0]), abs(ys[1] - ys[0])
    columns = np.unique(cols)
    lower = np.array([xs[rows[cols == j]].min() for j in columns])
    upper = np.array([xs[rows[cols == j]].max() for j in columns])
    width = upper - lower + cell_x
    strong = (width >= 0.20) & (width <= 0.72)
    if strong.mean() < 0.62 or strong.sum() * cell_y < 0.80:
        return None
    y = ys[columns[strong]]
    centre = (lower[strong] + upper[strong]) / 2
    slope, offset = np.polyfit(y, centre, 1)
    typical_width = np.median(width[strong])
    if (
        abs(slope) > 0.6
        or typical_width < 0.29
        or np.median(abs(centre - (slope * y + offset))) > 0.075
    ):
        return None
    interior = abs(xs[rows] - (slope * ys[cols] + offset)) < 0.35 * typical_width
    if not interior.any():
        return None
    row, col = rows[interior], cols[interior]
    asphalt = (rgb[row - flank, col] + rgb[row + flank, col]) / 2
    contrast = np.median(rgb[row, col] - asphalt, axis=0)
    return Band(float(y.min()), float(y.max()), slope, offset, typical_width, contrast)


def share_direction(left, right):
    if abs(left.slope - right.slope) <= 0.105:
        return True
    # A short measured end gives a noisy tangent. Require one common straight
    # centreline to stay inside the middle of *both* measured bands in this case.
    yl = (left.low_y + left.high_y) / 2
    yr = (right.low_y + right.high_y) / 2
    slope = (right.centre(yr) - left.centre(yl)) / (yr - yl)
    for band in (left, right):
        deviation = abs(band.slope - slope) * (band.high_y - band.low_y) / 2
        if deviation > 0.35 * band.width:
            return False
    return True


def find_bridges(xs, ys, weights, colours):
    dx, dy = abs(xs[1] - xs[0]), abs(ys[1] - ys[0])
    rgb = np.asarray(colours, dtype=float)
    luminance = ndimage.median_filter(rgb @ [0.25, 0.5, 0.25], size=(3, 3))
    good = weights > 0.085
    flank = max(1, round(0.53 / dx))
    asphalt = ndimage.median_filter(luminance, size=(3, max(1, round(0.13 / dy))))
    ahead, behind = np.roll(asphalt, flank, 0), np.roll(asphalt, -flank, 0)
    evidence = good & np.roll(good, flank, 0) & np.roll(good, -flank, 0)
    paint = evidence & (luminance > 92) & (luminance - np.maximum(ahead, behind) > 15)
    paint[:flank] = False
    paint[-flank:] = False
    footprint = np.ones((2, 3))
    paint = ndimage.binary_closing(ndimage.binary_opening(paint, footprint), footprint)
    labels, _ = ndimage.label(paint)
    bands = []
    for label, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None or (box[1].stop - box[1].start) * dy < 0.82:
            continue
        rows, cols = np.where(labels[box] == label)
        band = fit_band(rows + box[0].start, cols + box[1].start, xs, ys, rgb, flank)
        if band is not None:
            bands.append(band)

    candidates = []
    for left, right in combinations(sorted(bands, key=lambda band: band.low_y), 2):
        low, high = left.high_y, right.low_y
        gap, middle = high - low, (high + low) / 2
        if not 0.35 < gap < 5.5 or not low < 0 < high:
            continue
        if (
            not share_direction(left, right)
            or not 0.64 < left.width / right.width < 1.55
            or np.max(abs(left.contrast - right.contrast)) > 16
        ):
            continue
        if abs(left.centre(middle) - right.centre(middle)) > 0.85 * min(
            left.width, right.width
        ):
            continue
        bridge = Bridge(left, right)
        y = ys[(ys > low) & (ys < high)]
        x = bridge.centre(y)
        if x.min() < xs.min() or x.max() > xs.max():
            continue
        i = np.rint((x - xs[0]) / (xs[1] - xs[0])).astype(int)
        j = np.rint((y - ys[0]) / (ys[1] - ys[0])).astype(int)
        interior = (y > low + 0.10) & (y < high - 0.10)
        if (good[i, j] & interior).sum() > 0.35 * interior.sum():
            continue
        # At T junctions, an intersecting stripe may brighten one flank of the observed band.
        # Reject when *both* flanks agree the measured centre is unpainted.
        negative = (
            evidence[i, j]
            & interior
            & (luminance[i, j] - np.minimum(ahead[i, j], behind[i, j]) < 8)
        )
        if negative.sum() * dy > 0.13:
            continue
        candidates.append(bridge)
    # One end with two competing opposite bands gives an ambiguous correspondence.
    counts = {}
    for pair in candidates:
        for band in (pair.left, pair.right):
            counts[id(band)] = counts.get(id(band), 0) + 1
    return [p for p in candidates if counts[id(p.left)] == counts[id(p.right)] == 1]


def shade_bridges(bridges, xy, eligible_ground, weights, image, obstacles=None):
    """Return a float RGB result and inference mask; preserve depth and all history."""
    out = np.asarray(image).astype("f4", copy=True)
    inferred = np.zeros(weights.shape, bool)
    x, y = xy[..., 0], xy[..., 1]
    for bridge in bridges:
        left, right = bridge.left, bridge.right
        fraction = bridge.fraction(y)
        half_width = 0.5 * ((1 - fraction) * left.width + fraction * right.width)
        delta = abs(x - bridge.centre(y))
        mask = (
            eligible_ground
            & (weights < 0.105)
            & (y > left.high_y)
            & (y < right.low_y)
            & (delta < half_width + 0.02)
        )
        if obstacles is not None and mask.any():
            distance, _ = obstacles.query(xy[mask], distance_upper_bound=0.45)
            mask[mask] = np.isinf(distance)
        if not mask.any():
            continue
        alpha = np.clip(
            (half_width[mask] + 0.02 - delta[mask]) / 0.035, 0, 1
        ) * np.clip((0.105 - weights[mask]) / 0.07, 0, 1)
        t = fraction[mask, None]
        contrast = left.contrast * (1 - t) + right.contrast * t
        out[mask] += alpha[:, None] * contrast
        inferred[mask] = True
    return out, inferred


def fill_stop_bar(scene, world_xy, on_road, weights, image, road_surfaces):
    """Apply an appearance-only band bridge before shadows and the ego mesh."""
    from scipy.spatial import cKDTree

    if not scene.history or not (on_road & (weights < 0.105)).any():
        return image
    bridges = find_bridges(*observed_road_grid(scene))
    if not bridges:
        return image
    # The caller filtered the sensing vehicle's own returns; a painted road point
    # behind that vehicle must not be suppressed as if the vehicle were a foreign object.
    height = (
        road_surfaces[:, 2] - road_surfaces[:, :2] @ scene.plane[:2] - scene.plane[2]
    )
    above_road = (
        (height > 0.29) & (height < 3.5) & (abs(road_surfaces[:, :2]) < 16).all(axis=1)
    )
    obstacles = cKDTree(road_surfaces[above_road, :2]) if above_road.any() else None
    result, _ = shade_bridges(bridges, world_xy, on_road, weights, image, obstacles)
    return result
