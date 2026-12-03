"""Isolate the inventory shipping label, its shared edge, UVs and near-plane clipping."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import mujoco
import numpy as np
from benchmark_inventory_raster import channels
from PIL import Image
from steward.inventory import SCENE_PATH
from steward_npu.renderer.dynamic_renderer import InventoryNpuRenderer, shutdown_worker


def orientation(rendered, source):
    y, x = np.where(rendered.max(2) > 0)
    crop = rendered[y.min() : y.max() + 1, x.min() : x.max() + 1].mean(2)
    with Image.open(source) as image:
        src = np.asarray(
            image.convert("L").resize(crop.shape[::-1], Image.Resampling.BILINEAR)
        )

    def correlation(reference):
        return float(
            np.corrcoef(crop[2:-2, 2:-2].ravel(), reference[2:-2, 2:-2].ravel())[0, 1]
        )

    return {
        "upright_correlation": correlation(src),
        "flipped_correlation": correlation(src[::-1]),
    }


def measure(folder):
    folder.mkdir(parents=True, exist_ok=True)
    report = {}
    assets = SCENE_PATH.parent
    for view, yaw, distance, near in (
        ("front", 0, 0.17, 0.01),
        ("upright-control", 0, 0.17, 0.01),
        ("oblique", 50, 0.17, 0.01),
        ("clipped", 50, 0.12, 0.12),
        ("distant", 20, 0.60, 0.01),
    ):
        angle = np.deg2rad(yaw)
        direction = np.array([np.sin(angle), np.cos(angle), 0])
        right = np.array([np.cos(angle), -np.sin(angle), 0])
        position = np.array([0, -0.021, 0.172]) - direction * distance
        position_text = " ".join(map(str, position))
        right_text = " ".join(map(str, right))
        references, rendered = {}, {}
        for weight in ("500g", "5kg"):
            xml = f"""<mujoco><statistic extent="1"/><visual>
            <map znear="{near}" zfar="3"/><quality offsamples="4"/></visual>
            <asset><mesh name="label" file="{assets}/meshes/4ce34d50bdb04856.obj" inertia="shell"/>
            <texture name="t" type="2d" file="{assets}/textures/carton_small_{weight}.png" colorspace="sRGB"/>
            <material name="m" texture="t"/></asset>
            <worldbody><geom contype="0" conaffinity="0" type="mesh" mesh="label" material="m"/>
            <camera name="eye" pos="{position_text}"
            xyaxes="{right_text} 0 0 1"/></worldbody></mujoco>"""
            m = mujoco.MjModel.from_xml_string(xml)
            if view == "upright-control":
                m.mesh_texcoord[:, 1] = 1 - m.mesh_texcoord[:, 1]
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            with ExitStack() as stack:
                cpu = mujoco.Renderer(m, 240, 320)
                gpu = InventoryNpuRenderer(m, 240, 320)
                m.vis.quality.offsamples = 0
                center = mujoco.Renderer(m, 240, 320)
                m.vis.quality.offsamples = 4
                for r in (cpu, gpu, center):
                    stack.callback(r.close)
                rgb, z, ids = channels(gpu, d, "eye")
                cpu.update_scene(d, "eye")
                ref = cpu.render().copy()
                _, z0, id0 = channels(center, d, "eye")
            mask = (ids == 0) & (id0 == 0)
            if mask.sum() < 100:
                raise RuntimeError(f"Label outside test camera {view}")
            references[weight] = ref
            rendered[weight] = rgb
            report[f"{view}-{weight}"] = {
                "foreground_pixels": int((id0 == 0).sum()),
                "matched_pixels": int(mask.sum()),
                "foreground_iou": float(mask.sum() / ((ids == 0) | (id0 == 0)).sum()),
                "depth_p95_mm": float(
                    np.percentile(abs(z[mask] - z0[mask]), 95) * 1000
                ),
                "rgb_mae": float(abs(rgb[mask].astype(float) - ref[mask]).mean()),
                "depth_range_m": [float(z0[mask].min()), float(z0[mask].max())],
            }
            for backend, img in (("cpu", ref), ("npu", rgb)):
                if view in ("front", "upright-control"):
                    source = assets / "textures" / f"carton_small_{weight}.png"
                    report[f"{view}-{weight}"][backend + "_orientation"] = orientation(
                        img, source
                    )
                Image.fromarray(img).save(
                    folder / f"isolated-{view}-{weight}-{backend}.png"
                )
        # Compare only texels that distinguish the two weights in the reference image.
        distinct = abs(references["5kg"].astype(float) - references["500g"]).max(2) > 12
        if not distinct.any():
            raise RuntimeError(f"No distinguishable text in {view}")
        for own, other in (("5kg", "500g"), ("500g", "5kg")):
            row = report[f"{view}-{own}"]
            for key, weight in (("own_text_mae", own), ("other_text_mae", other)):
                row[key] = float(
                    abs(
                        rendered[own][distinct].astype(float)
                        - references[weight][distinct]
                    ).mean()
                )
            row["distinguishing_pixels"] = int(distinct.sum())
    (folder / "isolated.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(
        r["foreground_iou"] > 0.99
        and r["depth_p95_mm"] < 1
        and r["rgb_mae"] < 3
        and r["own_text_mae"] < r["other_text_mae"]
        for r in report.values()
    ):
        raise RuntimeError("Isolated shipping label failed")
    for weight in ("500g", "5kg"):
        for backend in ("cpu", "npu"):
            control = report[f"upright-control-{weight}"][backend + "_orientation"]
            if control["upright_correlation"] < 0.9:
                raise RuntimeError(
                    "UV control did not reproduce the source texture orientation"
                )
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    try:
        measure(p.parse_args().output)
    finally:
        shutdown_worker()
