"""Compare T2 inventory RGB, metric depth and geom IDs to single-sample MuJoCo."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from benchmark_inventory_raster import channels
from steward.glrender import free_camera
from steward.inventory import OVERVIEW, ROBOT_ID, scenario
from steward.inventory.world import InventoryWorld
from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer, shutdown_worker


def metrics(reference, candidate):
    rgb, depth, ids = reference
    image, z, predicted = candidate
    if not np.isfinite(z).all() or not (predicted >= 0).any():
        raise ValueError("Inventory frame has invalid depth or no visible objects")
    matched = (ids >= 0) & (ids == predicted)
    if not matched.any():
        raise ValueError("No matching foreground geometry")
    return {
        "pixels": int(ids.size),
        "matching_foreground_pixels": int(matched.sum()),
        "id_agreement": float((ids == predicted).mean()),
        "matched_depth_p95_mm": float(np.percentile(abs(z[matched] - depth[matched]), 95) * 1000),
        "rgb_mae_0_255": float(abs(rgb.astype(np.int16) - image).mean()),
    }


def compare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    views = {}
    with ExitStack() as stack:
        stack.callback(shutdown_worker)
        sim = InventoryWorld(scenario()["sceneState"])
        stack.callback(sim.stop)
        model, data = sim.model, sim.data
        model.vis.quality.offsamples = 0
        label = model.geom("/World/Inventory/top_1/Item_0_0/Visual/ShippingLabel").id
        closeup = free_camera({
            "lookat": data.geom_xpos[label].copy(), "distance": 0.32, "azimuth": 90, "elevation": -24,
        })
        cameras = [("overview", free_camera(OVERVIEW), 640, 480), ("label", closeup, 320, 240)]
        for sensor in sim.robot_cameras(ROBOT_ID):
            name = sensor["id"]
            intr = sensor["intrinsics"]
            cameras.append((name, sim.robot_camera_name(ROBOT_ID, name), intr["width"], intr["height"]))
        renderers = {
            (w, h): (stack.enter_context(mujoco.Renderer(model, h, w)),
                     stack.enter_context(TexNpuRenderer(model, h, w)))
            for w, h in sorted({(w, h) for _, _, w, h in cameras})
        }
        initial_ids = {}
        for pose in ("initial", "moved"):
            if pose == "moved":
                body = model.geom_bodyid[label]
                data.qpos[model.jnt_qposadr[model.body_jntadr[body]]] += 0.07
                sim.command(ROBOT_ID, {
                    "base": [0.05, -1.05, np.pi / 2], "joints": {"L_joint1": 0.12, "R_joint1": -0.12},
                })
                mujoco.mj_step(model, data, nstep=650)
                mujoco.mj_forward(model, data)
            for name, cam, w, h in cameras:
                reference, candidate = [channels(r, data, cam) for r in renderers[w, h]]
                view = metrics(reference, candidate)
                ref_rgb, _, ref_ids = reference
                rgb, _, ids = candidate
                if name == "label":
                    on_label = (ref_ids == label) & (ids == label)
                    view["native_label_pixels"] = int((ref_ids == label).sum())
                    view["matching_label_pixels"] = int(on_label.sum())
                    if on_label.any():
                        expected, actual = ref_rgb[on_label], rgb[on_label]
                        view["label_rgb_mae_0_255"] = float(abs(expected.astype(np.int16) - actual).mean())
                        a, b = expected.mean(axis=1), actual.mean(axis=1)
                        if a.std() > 0 and b.std() > 0:
                            view["label_intensity_correlation"] = float(np.corrcoef(a, b)[0, 1])
                if pose == "initial":
                    initial_ids[name] = ref_ids
                else:
                    changed = ref_ids != initial_ids[name]
                    view["changed_pixels"] = int(changed.sum())
                    if changed.any():
                        view["changed_id_agreement"] = float((ref_ids[changed] == ids[changed]).mean())
                key = f"{pose}-{name}"
                views[key] = view
                Image.fromarray(np.concatenate([ref_rgb, rgb], axis=1)).save(folder / f"{key}.png")
                print(key, view, flush=True)
    report = {
        "mujoco": mujoco.__version__, "native_offsamples": 0,
        "image_columns": ["native", "npu_tex"], "views": views,
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    compare(parser.parse_args().output)
