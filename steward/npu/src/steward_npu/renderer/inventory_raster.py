"""Single-device tiled rasterizer for opaque inventory cameras."""

from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import normalize

from .inventory_textures import Textures
from .raster_setup import bin_tiles, primitive_mesh, project, prune_occluded

CENTER = (0.5, 0.5)
MSAA = ((0.375, 0.875), (0.875, 0.625), (0.125, 0.375), (0.625, 0.125))


def _evaluate(coeff, row, x, y):
    return (
        x * coeff[:, None, :, row, 0]
        + y * coeff[:, None, :, row, 1]
        + coeff[:, None, :, row, 2]
    )


class InventoryRaster:
    """Cache immutable geometry and textures; prepare visibility once for all samples."""

    def __init__(self, meshes, appearance, quads, slices, device="npu", tile=8):
        self.device, self.tile = device, tile
        self.records = {}
        vertices, normals, coords = [], [], []
        offset = 0

        def append(key, p, n, uv):
            nonlocal offset
            self.records[key] = (offset, len(p), p.min((0, 1)), p.max((0, 1)))
            vertices.append(p)
            normals.append(n)
            coords.append(uv)
            offset += len(p)

        for key, (v, f) in meshes.items():
            n, uv = appearance["corners"][key]
            append(key, v[f], n, uv)
        for key, kind in ((-1, "box"), (-2, "cylinder")):
            p, n = primitive_mesh(kind, quads, slices)
            append(key, p, n, np.zeros((*n.shape[:2], 2), np.float32))
        self.vertices = np.concatenate(vertices)
        self.points = self.tensor(self.vertices)
        self.normals = self.tensor(np.concatenate(normals))
        self.coords = self.tensor(np.concatenate(coords))
        self.textures = Textures(appearance["textures"], self.tensor)

    def tensor(self, a):
        return torch.as_tensor(np.ascontiguousarray(a), device=self.device)

    def sync(self):
        if self.device == "npu":
            torch.npu.synchronize()

    def setup(self, f, mesh_only=False):
        w, h = f["width"], f["height"]
        near, far = f["near"], f["far"]
        focal = near * h / (f["top"] - f["bottom"])
        cx = w / 2 - f["center"] * focal / near
        cy = h * f["top"] / (f["top"] - f["bottom"])
        projection = np.array([[focal, 0, 0], [0, -focal, 0], [cx, cy, 1]], np.float64)
        keys = np.where(f["mesh"] >= 0, f["mesh"], np.where(f["type"] == 6, -1, -2))
        records = [self.records[k] for k in keys]
        start, count, lo, hi = map(np.asarray, zip(*records))
        scale = np.where(keys[:, None] < 0, f["size"], 1.0)
        axes = scale[:, :, None] * (f["rotation"].transpose(0, 2, 1) @ f["basis"])
        origins = (f["pos"] - f["eye"]) @ f["basis"]
        center = origins + (((lo + hi) / 2)[:, None] @ axes)[:, 0]
        radius = (((hi - lo) / 2)[:, None] @ np.abs(axes))[:, 0]
        # A plane's support distance provides conservative instance-level culling.
        frustum = np.array(
            [[focal, 0, cx], [-focal, 0, w - cx], [0, -focal, cy], [0, focal, h - cy]]
        )
        keep = (
            (center @ frustum.T + radius @ np.abs(frustum.T) >= 0).all(1)
            & (center[:, 2] + radius[:, 2] >= near)
            & (center[:, 2] - radius[:, 2] <= far)
        )
        if mesh_only:
            keep &= keys >= 0
        p, bounds, owners = project(
            self.vertices,
            start,
            count,
            axes @ projection,
            origins @ projection,
            np.flatnonzero(keep),
            near,
            far,
            w,
            h,
            self.tile,
        )
        rows, cols = (h + self.tile - 1) // self.tile, (w + self.tile - 1) // self.tile
        bins = bin_tiles(p, bounds, rows, cols, self.tile)
        return (
            p,
            owners,
            scale,
            prune_occluded(p, *bins, cols, self.tile, near, far),
            rows,
            cols,
        )

    def coverage(self, f, planes, bins, rows, cols, locations):
        starts, counts, refs = bins
        n = self.tile
        pixel = np.arange(n * n)
        ns = len(locations)
        best = torch.zeros((rows * cols, n * n * ns), device=self.device)
        winner = torch.full_like(best, -1, dtype=torch.int32)
        occupancy = np.ceil(np.log2(np.maximum(counts, 1))).astype(int)
        samples = np.array(locations, np.float32)
        for level in np.unique(occupancy[counts > 0]):
            tiles = np.flatnonzero((counts > 0) & (occupancy == level))
            limit = 2 ** int(level)
            # Bound the largest live tensor even for a densely occupied tile.
            columns = min(limit, max(1, 1048576 // (n * n * ns)))
            batch = max(1, 1048576 // (n * n * ns * columns))
            for first in range(0, len(tiles), batch):
                tile = tiles[first : first + batch]
                key = self.tensor(tile)
                x = (tile[:, None] % cols) * n + pixel % n
                y = (tile[:, None] // cols) * n + pixel // n
                x = self.tensor(
                    (x[:, :, None] + samples[:, 0])
                    .astype("f")
                    .reshape(len(tile), -1, 1)
                )
                y = self.tensor(
                    (y[:, :, None] + samples[:, 1])
                    .astype("f")
                    .reshape(len(tile), -1, 1)
                )
                best_z, face = best[key], winner[key]
                for offset in range(0, int(counts[tile].max()), columns):
                    c = np.arange(offset, min(offset + columns, counts[tile].max()))
                    source = starts[tile, None] + np.minimum(c, counts[tile, None] - 1)
                    tri = self.tensor(refs[source])
                    coeff = planes[tri.long()]

                    z = _evaluate(coeff, 3, x, y)
                    valid = (z > 1 / f["far"]) & (z < 1 / f["near"])
                    for k in range(3):
                        edge = _evaluate(coeff, k, x, y)
                        a, b = coeff[:, None, :, k, 0], coeff[:, None, :, k, 1]
                        inclusive = (a > 0) | ((a == 0) & (b > 0))
                        valid &= (edge > 0) | ((edge == 0) & inclusive)
                    z, index = torch.where(valid, z, 0.0).max(-1)
                    face = torch.where(z > best_z, tri.gather(1, index), face)
                    best_z = torch.maximum(z, best_z)
                best[key], winner[key] = best_z, face

        def untile(value):
            return (
                value.reshape(rows, cols, n, n, ns)
                .transpose(1, 2)
                .reshape(rows * n, cols * n, ns)[: f["height"], : f["width"]]
            )

        return untile(best), untile(winner)

    def corner_light(self, f, g, face, scale):
        rot = self.tensor(f["rotation"])[g].transpose(1, 2)
        vertices = (self.points[face] * scale[g, None]) @ rot
        normals = normalize(self.normals[face] @ rot, dim=-1)
        view = normalize(self.tensor(f["eye"] - f["pos"])[g, None] - vertices, dim=-1)
        albedo = self.tensor(f["rgba"])[g, None, :3]
        lit = albedo * self.tensor(f["emission"])[g, None, None]
        if not f["lights"]:
            lit = lit + albedo * 0.3
        for light in f["lights"]:
            l = normalize(-self.tensor(light["dir"]), dim=0)
            diffuse = (normals * l).sum(-1).clamp_min(0)
            half = normalize(l + view, dim=-1)
            spec = (normals * half).sum(-1).clamp_min(0) ** (
                128 * self.tensor(f["shininess"])[g, None]
            )
            lit = (
                lit
                + albedo
                * (
                    self.tensor(light["ambient"])
                    + diffuse[:, :, None] * self.tensor(light["diffuse"])
                )
                + ((diffuse > 0) * spec * self.tensor(f["specular"])[g, None])[
                    :, :, None
                ]
                * self.tensor(light["specular"])
            )
        return lit.expand(-1, 3, -1).clamp(0, 1)

    def shade(self, f, planes, owners, scale, winners):
        g, face = self.tensor(owners).long().unbind(-1)
        lit = self.corner_light(f, g, face, self.tensor(scale.astype("f")))
        uv = self.coords[face] * self.tensor(f["repeat"])[g, None]
        textures = self.tensor(f["texture"])[g].long() + 1
        h, w, ns = winners.shape
        raw = torch.zeros((h * w, 3), device=self.device)
        for first in range(0, h * w, 32768):
            pix = torch.arange(first, min(first + 32768, h * w), device=self.device)
            tri = winners.reshape(-1, ns)[pix].long()
            index = tri.clamp_min(0)
            x, y = (pix % w)[:, None, None] + 0.5, (pix // w)[:, None, None] + 0.5
            p = planes[index][:, :, :3]
            numerator = p[:, :, :, 0] * x + p[:, :, :, 1] * y + p[:, :, :, 2]

            def weights(a):
                d = a.sum(-1, keepdim=True)
                return a / torch.where(d.abs() > 1e-12, d, 1.0)

            weights0 = weights(numerator)
            colors = (lit[index] * weights0[:, :, :, None]).sum(2)
            # Attribute gradients at the pixel centre determine the mip level.
            coord = uv[index]
            xy = (coord * weights0[:, :, :, None]).sum(2)
            gradients = torch.stack(
                [
                    (
                        (weights(numerator + p[:, :, :, k]) - weights0)[:, :, :, None]
                        * coord
                    ).sum(2)
                    for k in (0, 1)
                ],
                2,
            )
            tex = textures[index].reshape(-1)
            sampled = self.textures.sample(
                tex, xy.reshape(-1, 2), gradients.reshape(-1, 2, 2)
            )
            colors = colors * sampled.reshape_as(colors)
            raw[pix] = (
                torch.where((tri >= 0)[:, :, None], colors, 0.0).clamp(0, 1).mean(1)
            )
        return (raw.reshape(h, w, 3) * 255).round().byte()

    @torch.inference_mode()
    def render(self, f, geom_type, depth_only=False, hybrid=False):
        start = perf_counter()
        p, owners, scale, bins, rows, cols = self.setup(f, mesh_only=hybrid)
        prepared = perf_counter()
        samples = f.get("samples", 0)
        if samples not in (0, 1, 4):
            raise ValueError(f"Unsupported sample count {samples}")
        locations = (CENTER, *MSAA) if samples == 4 and not depth_only else (CENTER,)
        planes = self.tensor(p)
        z, win = self.coverage(f, planes, bins, rows, cols, locations)
        center = win[:, :, 0].long()
        if len(owners):
            ids = self.tensor(f["id"][owners[:, 0]])[center.clamp_min(0)]
            ids = torch.where(center >= 0, ids, -1)
        else:
            ids = torch.full_like(center, -1, dtype=torch.int32)
        depth = torch.where(center >= 0, z[:, :, 0].reciprocal(), f["far"])
        if hybrid:
            from .primitive_depth import merge_primitives

            depth, ids = merge_primitives(self, f, depth, ids)
        self.sync()
        covered = perf_counter()
        if depth_only:
            rgb = None
        elif len(owners):
            rgb = self.shade(
                f, planes, owners, scale, win[:, :, 1:] if samples == 4 else win
            )
        else:
            rgb = torch.zeros((*center.shape, 3), dtype=torch.uint8, device=self.device)
        self.sync()
        shaded = perf_counter()
        depth, ids = depth.cpu().numpy(), ids.cpu().numpy()
        seg = np.stack((ids, np.where(ids >= 0, geom_type, -1)), axis=-1).astype(
            np.int32
        )
        buffers = (None if rgb is None else rgb.cpu().numpy(), depth, seg)
        return buffers, {
            "setup_s": prepared - start,
            "coverage_s": covered - prepared,
            "shade_s": shaded - covered,
            "readback_s": perf_counter() - shaded,
            "projected_faces": len(p),
            "tile_refs": len(bins[2]),
        }
