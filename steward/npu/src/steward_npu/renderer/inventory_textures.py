"""Shade visible inventory surfaces on the tensor device in linear texture space."""

import hashlib

import numpy as np
import torch


class Textures:
    """Packed trilinear mip levels with a white texel for untextured materials."""

    def __init__(self, textures, tensor):
        pixels, records, cache = [], [], {}
        offset = 0
        for data, srgb in [(np.full((1, 1, 3), 255, np.uint8), False), *textures]:
            key = data.shape, bool(srgb), hashlib.sha256(data).digest()
            if key not in cache:
                level = data.astype(np.float32) / 255
                if srgb:
                    level = np.where(
                        level <= 0.04045,
                        level / 12.92,
                        ((level + 0.055) / 1.055) ** 2.4,
                    )
                levels = []
                while True:
                    h, w = level.shape[:2]
                    levels.append((offset, w, h))
                    pixels.append(level.reshape(-1, 3))
                    offset += w * h
                    if h == w == 1:
                        break
                    # Inventory assets have even dimensions up to the last few mip levels.
                    y = np.arange(max(h // 2, 1)) * 2
                    x = np.arange(max(w // 2, 1)) * 2
                    level = (
                        sum(
                            level[
                                np.minimum(y + dy, h - 1)[:, None],
                                np.minimum(x + dx, w - 1),
                            ]
                            for dy in (0, 1)
                            for dx in (0, 1)
                        )
                        * 0.25
                    )
                cache[key] = levels
            records.append(cache[key])
        count = max(map(len, records))
        self.pixels = tensor(np.concatenate(pixels))
        self.levels = tensor(
            np.array([r + [r[-1]] * (count - len(r)) for r in records])
        )
        self.last = count - 1

    def sample(self, texture, uv, gradients):
        width_height = self.levels[texture, 0, 1:].float()
        footprint = torch.linalg.vector_norm(
            gradients * width_height[:, None], dim=-1
        ).amax(-1)
        lod = footprint.clamp_min(1).log2().clamp_max(self.last)
        coarse = lod.long()

        def bilinear(level):
            base, w, h = self.levels[texture, level].unbind(-1)
            xy = uv * torch.stack((w, h), -1) - 0.5
            ij = xy.floor()
            fx, fy = (xy - ij).unbind(-1)
            x, y = ij.long().unbind(-1)

            def fetch(dx, dy):
                return self.pixels[base + ((y + dy) % h) * w + (x + dx) % w]

            return torch.lerp(
                torch.lerp(fetch(0, 0), fetch(1, 0), fx[:, None]),
                torch.lerp(fetch(0, 1), fetch(1, 1), fx[:, None]),
                fy[:, None],
            )

        return torch.lerp(
            bilinear(coarse),
            bilinear((coarse + 1).clamp_max(self.last)),
            (lod - coarse)[:, None],
        )
