"""Prepare homogeneous edge equations and conservative screen-tile candidates."""

import numpy as np
from numba import njit


def primitive_mesh(kind, quads, slices):
    """Unit primitive triangles with separate corner normals at caps and edges."""
    triangles, normals = [], []

    def add(p, n):
        triangles.append(p)
        normals.append(n)

    if kind == "box":
        for axis in range(3):
            x, y = [i for i in range(3) if i != axis]
            for sign in (-1, 1):
                n = np.eye(3)[axis] * sign
                for j in range(quads):
                    for i in range(quads):
                        points = []
                        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                            v = n.copy()
                            v[x] = 2 * (i + dx) / quads - 1
                            v[y] = (
                                (2 * (j + dy) / quads - 1)
                                * sign
                                * (-1 if axis == 1 else 1)
                            )
                            points.append(v)
                        for a, b, c in ((0, 1, 2), (1, 3, 2)):
                            add([points[a], points[b], points[c]], [n] * 3)
    else:
        for i in range(slices):
            angles = 2 * np.pi * np.array([i, i + 1]) / slices
            a, b = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(2)))
            top = np.array([0, 0, 1])
            add([a - top, b - top, a + top], [a, b, a])
            add([a + top, b - top, b + top], [a, b, b])
            add([top, a + top, b + top], [top] * 3)
            add([-top, b - top, a - top], [-top] * 3)
    return np.asarray(triangles, np.float32), np.asarray(normals, np.float32)


@njit(cache=True)
def _bounds(h, near, width, height, tile):
    """Project vertices and near-plane crossings to bound the clipped polygon."""
    left, top, right, bottom = float(width), float(height), -1.0, -1.0
    for i in range(3):
        a, b = h[i], h[(i + 1) % 3]
        if a[2] >= near:
            x, y = a[0] / a[2], a[1] / a[2]
            left, right = min(x, left), max(x, right)
            top, bottom = min(y, top), max(y, bottom)
        if (a[2] >= near) != (b[2] >= near):
            t = (near - a[2]) / (b[2] - a[2])
            x, y = (a[0] + t * (b[0] - a[0])) / near, (a[1] + t * (b[1] - a[1])) / near
            left, right = min(x, left), max(x, right)
            top, bottom = min(y, top), max(y, bottom)
    return (
        int(max(left, 0.0) // tile),
        int(max(top, 0.0) // tile),
        int(min(right, width - 1.0) // tile),
        int(min(bottom, height - 1.0) // tile),
    )


@njit(cache=True)
def project(
    vertices, starts, counts, axes, origins, visible, near, far, width, height, tile
):
    """Each inverse-matrix row evaluates one perspective weight divided by axial depth."""
    capacity = 0
    for g in visible:
        capacity += counts[g]
    planes = np.empty((capacity, 4, 3), np.float32)
    bounds = np.empty((capacity, 4), np.int32)
    owners = np.empty((capacity, 2), np.int32)
    used = 0
    h = np.empty((3, 3), np.float64)
    for g in visible:
        for face in range(starts[g], starts[g] + counts[g]):
            for i in range(3):
                for k in range(3):
                    h[i, k] = origins[g, k]
                    for j in range(3):
                        h[i, k] += vertices[face, i, j] * axes[g, j, k]
            if max(h[:, 2]) < near or min(h[:, 2]) > far:
                continue
            ax, ay, az = h[0]
            bx, by, bz = h[1]
            cx, cy, cz = h[2]
            ex, ey, ez = by * cz - bz * cy, bz * cx - bx * cz, bx * cy - by * cx
            det = ax * ex + ay * ey + az * ez
            if det >= -1e-15:
                continue
            x, y, right, bottom = _bounds(h, near, width, height, tile)
            if right < x or bottom < y:
                continue
            bounds[used] = (x, y, right, bottom)
            owners[used] = (g, face)
            planes[used, 0] = (ex / det, ey / det, ez / det)
            planes[used, 1] = (
                (cy * az - cz * ay) / det,
                (cz * ax - cx * az) / det,
                (cx * ay - cy * ax) / det,
            )
            planes[used, 2] = (
                (ay * bz - az * by) / det,
                (az * bx - ax * bz) / det,
                (ax * by - ay * bx) / det,
            )
            planes[used, 3] = (
                (ex + cy * az - cz * ay + ay * bz - az * by) / det,
                (ey + cz * ax - cx * az + az * bx - ax * bz) / det,
                (ez + cx * ay - cy * ax + ax * by - ay * bx) / det,
            )
            used += 1
    return planes[:used], bounds[:used], owners[:used]


@njit(cache=True)
def bin_tiles(planes, bounds, rows, cols, size):
    """Two passes produce a packed list of candidate triangle indices per tile."""
    counts = np.zeros(rows * cols, np.int64)
    starts = np.zeros_like(counts)
    refs = np.empty(0, np.int32)
    for iteration in range(2):
        for face in range(len(planes)):
            left, top, right, bottom = bounds[face]
            for y in range(top, bottom + 1):
                for x in range(left, right + 1):
                    for a, b, c in planes[face, :3]:
                        best = (
                            a * (x * size + (size if a > 0 else 0))
                            + b * (y * size + (size if b > 0 else 0))
                            + c
                        )
                        if best < -1e-5:
                            break
                    else:
                        key = y * cols + x
                        if iteration:
                            refs[starts[key] + counts[key]] = face
                        counts[key] += 1
        if iteration == 0:
            starts = np.cumsum(counts) - counts
            refs = np.empty(counts.sum(), np.int32)
            counts[:] = 0
    return starts, counts, refs


@njit(cache=True)
def prune_occluded(planes, starts, counts, refs, cols, size, near, far):
    """Reject whole triangles in tiles covered by a closer opaque triangle at every point."""
    kept = np.empty_like(refs)
    new_starts, new_counts = np.empty_like(starts), np.zeros_like(counts)
    end = 0
    for tile in range(len(starts)):
        x, y = tile % cols * size, tile // cols * size
        floor = 1 / far
        indices = refs[starts[tile] : starts[tile] + counts[tile]]
        for face in indices:
            for a, b, c in planes[face, :3]:
                if a * x + b * y + c + size * (min(a, 0) + min(b, 0)) <= 1e-5:
                    break
            else:
                a, b, c = planes[face, 3]
                base = a * x + b * y + c
                if base + size * (max(a, 0) + max(b, 0)) < 1 / near:
                    floor = max(floor, base + size * (min(a, 0) + min(b, 0)))
        new_starts[tile] = end
        for face in indices:
            a, b, c = planes[face, 3]
            if a * x + b * y + c + size * (max(a, 0) + max(b, 0)) >= floor * (1 - 1e-5):
                kept[end] = face
                end += 1
        new_counts[tile] = end - new_starts[tile]
    return new_starts, new_counts, kept[:end]
