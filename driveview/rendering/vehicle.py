"""Original, unbranded vehicle exterior, in metres in the ego coordinate frame."""

from functools import lru_cache, partial
from itertools import pairwise

import numpy as np
from scipy.interpolate import PchipInterpolator

PAINT, GLASS, SILL, RUBBER, ALLOY, HEADLAMP, TAILLAMP, SEAL, PLATE, ROTOR, RED_LENS = (
    range(11)
)
PALETTE = np.array(
    [
        [96, 137, 138],
        [23, 39, 46],
        [46, 56, 61],
        [30, 33, 35],
        [162, 168, 166],
        [210, 223, 225],
        [146, 34, 32],
        [28, 34, 38],
        [167, 173, 166],
        [83, 87, 88],
        [90, 25, 27],
    ],
    dtype="f4",
)


@lru_cache(maxsize=1)
def vehicle_mesh():
    """Loft the body and glazing, then revolve the wheels and plain lamp lenses."""
    vertices, triangles, materials = [], [], []

    def skin(grid, material, *, closed=True):
        # Rows run between sections. The last column joins the first.
        rows, cols, _ = grid.shape
        index = np.arange(rows * cols).reshape(rows, cols) + len(vertices)
        a, b = index[:-1], index[1:]
        c, d = np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)
        triangles.extend(np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3))
        vertices.extend(grid.reshape(-1, 3))
        materials.extend(np.broadcast_to(material, (rows, cols)).ravel())
        if not closed:
            return
        for end, invert in ((0, True), (-1, False)):
            ring = index[end]
            hub = len(vertices)
            vertices.append(grid[end].mean(axis=0))
            materials.append(materials[int(ring[0])])
            next_ring = np.roll(ring, -1)
            if invert:
                ring, next_ring = next_ring, ring
            triangles.extend(np.column_stack((np.full(cols, hub), next_ring, ring)))

    def panel(grid, material, outward):
        rows, cols, _ = grid.shape
        index = np.arange(rows * cols).reshape(rows, cols) + len(vertices)
        a, b, c, d = index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]
        faces = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
        sample = np.cross(grid[-1, 0] - grid[0, 0], grid[-1, -1] - grid[0, 0])
        if sample @ outward < 0:
            faces = faces[:, ::-1]
        triangles.extend(faces)
        vertices.extend(grid.reshape(-1, 3))
        materials.extend([material] * (rows * cols))

    def bead(path, radius, material, reference):
        tangent = np.gradient(path, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        across = np.cross(tangent, reference)
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
        normal = np.cross(across, tangent)
        phi = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        skin(
            path[:, None, :]
            + radius
            * (
                np.cos(phi)[None, :, None] * across[:, None, :]
                + np.sin(phi)[None, :, None] * normal[:, None, :]
            ),
            material,
        )

    def ellipsoid(center, radii, material):
        t = np.linspace(-1.56, 1.56, 17)[:, None]
        angle = np.linspace(0, 2 * np.pi, 44, endpoint=False)
        points = np.stack(
            np.broadcast_arrays(
                np.sin(t), np.cos(t) * np.cos(angle), -np.cos(t) * np.sin(angle)
            ),
            axis=-1,
        )
        skin(np.array(center) + points * radii, material)

    # Longitudinal body stations: position, half-width, deck height, lower edge.
    stations = np.array(
        [
            [-1.04, 0.67, 0.76, 0.33],
            [-0.97, 0.83, 0.86, 0.26],
            [-0.72, 0.92, 0.94, 0.22],
            [-0.21, 0.95, 0.97, 0.20],
            [0.55, 0.94, 0.94, 0.19],
            [1.45, 0.94, 0.92, 0.19],
            [2.34, 0.95, 0.88, 0.20],
            [2.84, 0.93, 0.82, 0.22],
            [3.25, 0.85, 0.74, 0.25],
            [3.49, 0.66, 0.65, 0.31],
            [3.56, 0.45, 0.57, 0.37],
        ]
    )
    x = np.linspace(stations[0, 0], stations[-1, 0], 145)[:, None]
    body_profile = PchipInterpolator(stations[:, 0], stations[:, 1:])
    width, deck, bottom = np.moveaxis(body_profile(x), -1, 0)
    angle = np.linspace(0, 2 * np.pi, 80, endpoint=False)[None, :]
    # Viewed along +x the ring winds clockwise, giving outward surface normals.
    side = np.sign(np.cos(angle)) * np.abs(np.cos(angle)) ** 0.65
    up = -np.sign(np.sin(angle)) * np.abs(np.sin(angle)) ** 0.58
    belt = bottom + 0.63 * (deck - bottom)
    z = belt + np.where(up >= 0, deck - belt, belt - bottom) * up
    axles = (-0.20, 2.67)
    axle_distance = np.minimum(abs(x - axles[0]), abs(x - axles[1]))
    cut = np.sqrt(np.maximum(0, 0.373**2 - axle_distance**2))
    arch = np.where(axle_distance < 0.373, 0.34 + cut, bottom)
    arch_blend = np.clip((abs(side) - 0.67) / 0.26, 0, 1)
    z = np.maximum(z, bottom + (arch - bottom) * arch_blend)

    def flank_relief(x, z):
        doors = np.clip((x + 0.08) / 0.4, 0, 1) * np.clip((2.43 - x) / 0.4, 0, 1)
        return 0.013 * np.exp(-(((z - 0.80) / 0.034) ** 2)) - 0.017 * doors * np.exp(
            -(((z - 0.49) / 0.13) ** 2)
        )

    hull = np.stack(
        np.broadcast_arrays(x, (width + flank_relief(x, z)) * side, z), axis=-1
    )
    skin(hull, np.where((z < 0.31) & (abs(side) > 0.73), SILL, PAINT))

    # The arched passenger cell has separate front/rear glass, side windows and
    # a painted roof. Its own station curves define the silhouette.
    cabin = np.array(
        [
            [-0.93, 0.52, 0.76, 0.89],
            [-0.70, 0.84, 0.77, 1.06],
            [-0.32, 0.89, 0.79, 1.36],
            [0.14, 0.91, 0.80, 1.50],
            [0.85, 0.91, 0.80, 1.53],
            [1.31, 0.91, 0.79, 1.49],
            [1.78, 0.88, 0.78, 1.31],
            [2.23, 0.80, 0.78, 1.02],
            [2.52, 0.45, 0.78, 0.85],
        ]
    )
    x = np.linspace(cabin[0, 0], cabin[-1, 0], 155)[:, None]
    cabin_profile = PchipInterpolator(cabin[:, 0], cabin[:, 1:])
    width, base, top = np.moveaxis(cabin_profile(x), -1, 0)
    roof_curve = PchipInterpolator(
        [0, 0.44, 0.60, 0.68, 0.74, 0.80, 0.91, 0.97, 1],
        [1, 0.996, 0.986, 0.963, 0.91, 0.74, 0.365, 0.135, 0],
    )
    z = base + np.where(up >= 0, (top - base) * roof_curve(abs(side)), 0.09 * up)
    shell = np.stack(np.broadcast_arrays(x, width * side, z), axis=-1)
    skin(shell, PAINT)

    def canopy(x, y_fraction, offset):
        width, base, top = np.moveaxis(cabin_profile(x), -1, 0)
        curve = roof_curve(np.minimum(1, abs(y_fraction)))
        y = (width + offset) * y_fraction
        z = base + (top - base) * curve + offset * curve
        return np.stack(np.broadcast_arrays(x, y, z), axis=-1)

    for windshield in (False, True):
        for inset, material, offset in [(0, SEAL, 0.006), (0.023, GLASS, 0.011)]:
            u, v = np.meshgrid(
                np.linspace(-1 + inset, 1 - inset, 49),
                np.linspace(inset, 1 - inset, 28),
            )
            fraction = u * (0.665 + 0.151 * v)
            if windshield:
                start = 1.27 + 0.075 * u * u
                end = 2.35 - 0.155 * u * u
            else:
                start = -0.025 - 0.025 * u * u
                end = -0.72 + 0.09 * u * u
            panel(
                canopy(start + (end - start) * v, fraction, offset), material, [0, 0, 1]
            )

    # Wiper blades are set against the glass, with a small clearance for the seals.
    for left, right, x0, x1 in [
        (-0.66, 0.05, 2.24, 2.18),
        (0.11, 0.64, 2.22, 2.18),
        (-0.05, 0.56, -0.62, -0.52),
    ]:
        sweep = np.linspace(0, 1, 28)
        blade = canopy(x0 + (x1 - x0) * sweep, left + (right - left) * sweep, 0.020)
        bead(blade, 0.009, RUBBER, [0, 0, 1])

    def body_y(x, z, offset=0):
        width, deck, bottom = np.moveaxis(body_profile(x), -1, 0)
        belt = bottom + 0.63 * (deck - bottom)
        h = np.abs((z - belt) / np.where(z >= belt, deck - belt, belt - bottom))
        return (width + flank_relief(x, z)) * np.maximum(
            0.0001, 1 - np.minimum(h, 1) ** (2 / 0.58)
        ) ** (0.65 / 2) + offset

    # Paired door openings, a fixed rear quarter window and body-coloured pillars.
    for flank in (-1, 1):
        for ends in [
            (-0.57, -0.08, 0.10, 0.20),
            (0.13, 0.23, 0.88, 0.81),
            (0.904, 0.835, 2.17, 1.38),
        ]:
            for inset, mat, offset in [(0, SEAL, 0.009), (0.027, GLASS, 0.015)]:
                u, v = np.meshgrid(
                    np.linspace(inset, 1 - inset, 22), np.linspace(inset, 1 - inset, 21)
                )
                low0, top0, low1, top1 = ends
                x = (1 - u) * ((1 - v) * low0 + v * top0) + u * (
                    (1 - v) * low1 + v * top1
                )
                fraction = flank * (0.956 - v * (0.245 - 0.015 * (2 * u - 1) ** 2))
                panel(canopy(x, fraction, offset), mat, [0, flank, 1])
        # Door cutlines lie directly on the outer skin, including the lower sill.
        for path in [
            [
                (-0.46, 0.88),
                (-0.42, 0.76),
                (0.02, 0.64),
                (0.18, 0.34),
                (0.25, 0.29),
                (0.85, 0.29),
            ],
            [
                (0.88, 0.91),
                (0.86, 0.76),
                (0.83, 0.55),
                (0.82, 0.32),
                (0.85, 0.29),
                (1.93, 0.29),
            ],
            [(1.97, 0.83), (2.01, 0.70), (2.01, 0.49), (1.96, 0.31), (1.93, 0.29)],
        ]:
            path = np.asarray(path)
            pieces = np.concatenate(
                [np.linspace(a, b, 10, endpoint=False) for a, b in pairwise(path)]
                + [path[-1:]]
            )
            xx, zz = pieces.T
            bead(
                np.column_stack((xx, flank * body_y(xx, zz, 0.004), zz)),
                0.0055,
                SILL,
                [0, 1, 0],
            )
        for xx in (0.43, 1.03):
            zz = 0.827
            ellipsoid(
                [xx, flank * body_y(xx, zz, 0.009), zz], [0.082, 0.013, 0.012], SILL
            )
            ellipsoid(
                [xx + 0.01, flank * body_y(xx, zz, 0.016), zz + 0.006],
                [0.068, 0.013, 0.009],
                PAINT,
            )
        stalk = np.array(
            [
                [1.64, flank * 0.80, 0.97],
                [1.61, flank * 0.91, 0.99],
                [1.57, flank * 1.00, 1.04],
            ]
        )
        bead(stalk, 0.026, SEAL, [0, 0, 1])
        ellipsoid([1.56, flank * 1.016, 1.07], [0.115, 0.105, 0.068], SILL)
        ellipsoid([1.566, flank * 1.016, 1.093], [0.118, 0.107, 0.055], PAINT)
        ellipsoid([1.475, flank * 1.018, 1.071], [0.017, 0.073, 0.036], ALLOY)

    # Tire, recessed brake rotor, turned rim lip, individual paired spokes and lugs.
    phi = np.linspace(0, 2 * np.pi, 64, endpoint=False)[None, :]

    def wheel_surface(axle, flank, radius, lateral, material, closed=True):
        radius = np.array(radius)[:, None]
        lateral = np.array(lateral)[:, None]
        wheel = np.stack(
            np.broadcast_arrays(
                axle + radius * np.cos(phi),
                flank * lateral,
                0.338 + flank * radius * np.sin(phi),
            ),
            axis=-1,
        )
        skin(wheel, material, closed=closed)

    for axle in axles:
        for flank in (-1, 1):
            wheel_surface(
                axle,
                flank,
                [
                    0.226,
                    0.304,
                    0.328,
                    0.336,
                    0.335,
                    0.327,
                    0.31,
                    0.293,
                    0.279,
                    0.259,
                    0.237,
                    0.228,
                ],
                [
                    0.75,
                    0.75,
                    0.773,
                    0.805,
                    0.88,
                    0.911,
                    0.928,
                    0.933,
                    0.935,
                    0.936,
                    0.935,
                    0.927,
                ],
                RUBBER,
            )
            wheel_surface(
                axle, flank, [0.200, 0.201, 0.191], [0.915, 0.920, 0.925], ROTOR
            )
            wheel_surface(
                axle,
                flank,
                [0.227, 0.234, 0.236, 0.221, 0.211],
                [0.924, 0.934, 0.946, 0.950, 0.940],
                ALLOY,
                closed=False,
            )
            for ang in np.arange(6) * np.pi / 3:
                for fork in (-1, 1):
                    r, t = np.meshgrid(
                        np.linspace(0.055, 0.217, 12), np.linspace(-1, 1, 4)
                    )
                    angle = (
                        ang
                        + fork * (0.017 + 0.14 * (r / 0.217) ** 1.7)
                        + t * (0.011 / r)
                    )
                    spoke = np.stack(
                        [
                            axle + r * np.cos(angle),
                            flank
                            * (
                                0.948
                                + 0.011 * np.sin(r / 0.217 * np.pi)
                                - 0.006 * t * t
                            ),
                            0.338 + r * np.sin(angle),
                        ],
                        axis=-1,
                    )
                    panel(spoke, ALLOY, [0, flank, 0])
            wheel_surface(
                axle,
                flank,
                [0.068, 0.078, 0.069, 0.051],
                [0.941, 0.956, 0.963, 0.967],
                ALLOY,
            )
            for ang in np.arange(5) * 2 * np.pi / 5:
                ellipsoid(
                    [
                        axle + 0.050 * np.cos(ang),
                        flank * 0.965,
                        0.338 + 0.050 * np.sin(ang),
                    ],
                    [0.009, 0.005, 0.009],
                    SILL,
                )

    # Low neutral air inlet, blank registration inserts and compact corner lights.
    # End panels follow the longitudinal body curve instead of standing off the shell.
    def end_x(front, y, z):
        # Intersection with the actual rounded body at each panel point.
        lo = np.full_like(y, 2.65 if front else -1.04)
        hi = np.full_like(y, 3.56 if front else -0.18)
        for _ in range(18):
            middle = (lo + hi) * 0.5
            _, deck, bottom = np.moveaxis(body_profile(middle), -1, 0)
            inside = (abs(y) <= body_y(middle, z)) & (z < deck) & (z > bottom)
            advance = inside if front else ~inside
            lo = np.where(advance, middle, lo)
            hi = np.where(advance, hi, middle)
        return (lo + hi) * 0.5

    def deck_z(x, y):
        w, deck, bottom = np.moveaxis(body_profile(x), -1, 0)
        belt = bottom + 0.63 * (deck - bottom)
        return belt + (deck - belt) * np.maximum(
            0, 1 - np.minimum(abs(y) / w, 1) ** (2 / 0.65)
        ) ** (0.58 / 2)

    def draw_end_panel(front, mid_y, width, mid_z, height, material, offset, sweep=0):
        sign = 1 if front else -1
        u, v = np.meshgrid(np.linspace(-1, 1, 37), np.linspace(-1, 1, 11))
        y = mid_y + width * u * (1 - 0.11 * v**6)
        z = mid_z + height * v * (1 - 0.19 * u**6) + sweep * u
        x = end_x(front, y, z)
        panel(np.stack([x + sign * offset, y, z], axis=-1), material, [sign, 0, 0])

    for is_front in (False, True):
        end_panel = partial(draw_end_panel, is_front)
        # Functional bumper, recessed plate surround, lower cooling slot or valance.
        end_panel(0, 0.57, 0.392, 0.071, SILL, 0.009)
        end_panel(0, 0.204, 0.535, 0.047, SEAL, 0.009)
        end_panel(0, 0.192, 0.535, 0.037, PLATE, 0.012)
        if is_front:
            for zz in (0.364, 0.392, 0.420):
                end_panel(0, 0.445, zz, 0.004, ROTOR, 0.013)
        else:
            end_panel(0, 0.675, 0.342, 0.032, RUBBER, 0.013)
        for flank in (-1, 1):
            y = flank * (0.637 if is_front else 0.634)
            z = 0.644 if is_front else 0.717
            sweep = flank * (0.027 if is_front else 0.010)
            end_panel(y, 0.184, z, 0.049, SEAL, 0.011, sweep)
            end_panel(y, 0.176, z, 0.040, ALLOY if is_front else RED_LENS, 0.016, sweep)
            end_panel(
                y,
                0.153,
                z + 0.012,
                0.013,
                HEADLAMP if is_front else TAILLAMP,
                0.020,
                sweep,
            )
            end_panel(
                y,
                0.103,
                z - 0.015,
                0.005,
                HEADLAMP if is_front else TAILLAMP,
                0.021,
                sweep,
            )
            # Hood and tailgate joints terminate at their respective lamp housings.
            if is_front:
                xx = np.linspace(2.27, 3.37, 41)
                yy = flank * np.linspace(0.68, 0.51, 41)
                zz = deck_z(xx, yy) + 0.002
                bead(np.column_stack([xx, yy, zz]), 0.0045, SILL, [0, 1, 0])
            else:
                zz = np.array([0.76, 0.72, 0.65, 0.58, 0.50, 0.47, 0.455])
                yy = flank * np.array([0.75, 0.72, 0.695, 0.66, 0.60, 0.53, 0.43])
                bez = np.concatenate(
                    [
                        np.linspace(a, b, 8, endpoint=False)
                        for a, b in pairwise(np.column_stack([yy, zz]))
                    ]
                )
                yy, zz = bez.T
                xx = end_x(False, yy, zz) - 0.004
                bead(np.column_stack([xx, yy, zz]), 0.005, SEAL, [1, 0, 0])
        if not is_front:
            end_panel(0, 0.49, 0.456, 0.004, SILL, 0.009)

    verts = np.asarray(vertices, "f4")
    faces = np.asarray(triangles, "i4")
    normals = np.zeros_like(verts)
    corners = verts[faces]
    area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    for column in faces.T:
        np.add.at(normals, column, area)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    return verts, normals, faces, np.asarray(materials, dtype="u1")
