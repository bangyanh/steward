"""Analytic primitive depth for the mesh-only rasterization comparison."""

from types import SimpleNamespace

import numpy as np
import torch

from .kernels import TiledRenderer


def merge_primitives(renderer, frame, depth, ids):
    """Merge box and cylinder intersections into the rasterized mesh's axial z-buffer."""
    t = renderer.tensor
    size = renderer.tile
    height, width = depth.shape
    near, far = frame["near"], frame["far"]
    cols, rows = (width + size - 1) // size, (height + size - 1) // size
    pixels = np.arange(size * size)
    grid = np.arange(rows * cols)
    xx = (grid[:, None] % cols) * size + pixels % size
    yy = (grid[:, None] // cols) * size + pixels // size
    depth_tiles = depth[t(np.minimum(yy, height - 1)), t(np.minimum(xx, width - 1))]
    id_tiles = ids[t(np.minimum(yy, height - 1)), t(np.minimum(xx, width - 1))]
    focal = near * height / (frame["top"] - frame["bottom"])
    cx = width / 2 - frame["center"] * focal / near
    cy = height * frame["top"] / (frame["top"] - frame["bottom"])
    rot = frame["rotation"]
    axes = rot.transpose(0, 2, 1) @ frame["basis"]
    gsize = frame["size"]
    radius = (gsize[:, None] @ np.abs(axes))[:, 0]
    center = (frame["pos"] - frame["eye"]) @ frame["basis"]
    lo, hi = center - radius, center + radius
    z0, z1 = np.maximum(near, lo[:, 2]), np.maximum(near, hi[:, 2])

    def limits(axis):
        a, b = lo[:, axis], hi[:, axis]
        return a / np.where(a < 0, z0, z1), b / np.where(b > 0, z0, z1)

    x0, x1 = limits(0)
    y0, y1 = limits(1)
    left = np.maximum(0, np.floor((cx + focal * x0) / size)).astype(int)
    right = np.minimum(cols - 1, np.floor((cx + focal * x1) / size)).astype(int)
    top = np.maximum(0, np.floor((cy - focal * y1) / size)).astype(int)
    bottom = np.minimum(rows - 1, np.floor((cy - focal * y0) / size)).astype(int)
    origins = t(((frame["eye"] - frame["pos"])[:, None] @ rot)[:, 0])
    axis_device, size_device, id_device = t(axes), t(gsize), t(frame["id"])
    for kind in (5, 6):
        geoms = np.flatnonzero(
            (frame["type"] == kind)
            & (hi[:, 2] > near)
            & (lo[:, 2] < far)
            & (left <= right)
            & (top <= bottom)
        )
        if not len(geoms):
            continue
        tile_ids = []
        candidates = []
        for g in geoms:
            ys = np.arange(top[g], bottom[g] + 1)
            xs = np.arange(left[g], right[g] + 1)
            tile_ids.append((ys[:, None] * cols + xs).ravel())
            candidates.append(np.full(len(ys) * len(xs), g))
        tile_ids = np.concatenate(tile_ids)
        gids = np.concatenate(candidates)[np.argsort(tile_ids, kind="stable")]
        counts = np.bincount(tile_ids, minlength=cols * rows)
        starts = np.cumsum(counts) - counts
        levels = np.ceil(np.log2(np.maximum(counts, 1))).astype(int)
        for level in np.unique(levels[counts > 0]):
            tiles = grid[(counts > 0) & (levels == level)]
            chunk = max(1, 524288 // (len(pixels) * 2 ** int(level)))
            for i in range(0, len(tiles), chunk):
                tileset = tiles[i : i + chunk]
                key = t(tileset)
                col = np.arange(counts[tileset].max())
                g = t(
                    gids[
                        starts[tileset, None]
                        + np.minimum(col, counts[tileset, None] - 1)
                    ]
                )
                basis = axis_device[g][:, None]
                dx = t(((xx[tileset] + 0.5 - cx) / focal).astype("f"))[:, :, None, None]
                dy = t(((cy - yy[tileset] - 0.5) / focal).astype("f"))[:, :, None, None]
                ray = basis[..., 2] + dx * basis[..., 0] + dy * basis[..., 1]
                flat = SimpleNamespace(
                    size=size_device[g].reshape(-1, 3),
                    box_only=(kind == 6),
                    box=torch.full_like(g.flatten(), kind == 6, dtype=torch.bool),
                )
                hits = TiledRenderer.selected_hits(
                    flat,
                    ray.transpose(0, 1).reshape(len(pixels), -1, 3),
                    origins[g].reshape(1, -1, 3),
                    near,
                    far,
                    cull=True,
                )
                z, index = (
                    hits.reshape(len(pixels), len(tileset), -1).transpose(0, 1).min(-1)
                )
                geom = id_device[g].gather(1, index)
                prior = depth_tiles[key]
                take = (z < prior) | ((z == prior) & (z < far) & (geom < id_tiles[key]))
                depth_tiles[key] = torch.minimum(z, prior)
                id_tiles[key] = torch.where(take, geom, id_tiles[key])

    def image(value):
        return (
            value.reshape(rows, cols, size, size)
            .transpose(1, 2)
            .reshape(rows * size, cols * size)[:height, :width]
        )

    return image(depth_tiles), image(id_tiles)
