"""Validate inventory RGB, depth, and geometry IDs against an OSMesa reference."""

import argparse
import json
import os
import platform
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from PIL import Image
from steward.inventory import OVERVIEW, ROBOT_ID, scenario
from steward.inventory.world import InventoryWorld
from steward.world.sim import free_camera
from steward_npu.renderer.dynamic_renderer import InventoryNpuRenderer, shutdown_worker


def channels(renderer, data, cam):
    renderer.update_scene(data, cam)
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering()
    ids = renderer.render()[..., 0].copy()
    renderer.disable_segmentation_rendering()
    return rgb, depth, ids


def measure(folder, pairs):
    folder.mkdir(parents=True, exist_ok=True)
    sim = InventoryWorld(scenario()["sceneState"])
    model, data = sim.model, sim.data
    report = {"views": {}, "samples": int(model.vis.quality.offsamples)}
    report.update(
        mujoco=mujoco.__version__,
        host=platform.machine(),
        npu_device=os.environ["NPU_DEVICE"],
        lp_threads=os.environ.get("LP_NUM_THREADS"),
        warmup=2,
        pairs=pairs,
    )
    initial_ids = {}
    with ExitStack() as stack:
        stack.callback(sim.stop)
        stack.callback(shutdown_worker)
        sensors = [
            (
                c["id"],
                sim.robot_camera_name(ROBOT_ID, c["id"]),
                c["intrinsics"]["width"],
                c["intrinsics"]["height"],
            )
            for c in sim.robot_cameras(ROBOT_ID)
        ]
        renderers = {}

        def get(w, h):
            if (w, h) not in renderers:
                npu = InventoryNpuRenderer(model, h, w)
                ref = mujoco.Renderer(model, h, w)
                samples = model.vis.quality.offsamples
                try:
                    model.vis.quality.offsamples = 0
                    centre = mujoco.Renderer(model, h, w)
                finally:
                    model.vis.quality.offsamples = samples
                renderers[w, h] = npu, ref, centre
                for r in renderers[w, h]:
                    stack.callback(r.close)
            return renderers[w, h]

        def capture(name, cam, w, h):
            npu, ref, centre = get(w, h)
            ref.update_scene(data, cam)
            expected = ref.render().copy()
            _, z0, id0 = channels(centre, data, cam)
            rgb, depth, ids = channels(npu, data, cam)
            error = np.abs(rgb.astype(int) - expected)
            match = (ids == id0) & (id0 >= 0)
            if not match.any():
                raise ValueError("empty foreground")
            metrics = {
                "width": w,
                "height": h,
                "rgb_mae": float(error.mean()),
                "rgb_p95": float(np.percentile(error, 95)),
                "id_agreement": float((ids == id0).mean()),
                "matched_depth_p95_mm": float(
                    1000 * np.percentile(np.abs(depth[match] - z0[match]), 95)
                ),
                "timing": npu.last_timing,
            }
            if name.startswith("initial-"):
                initial_ids[name[8:]] = id0.copy()
            elif name.startswith("moved-") and name[6:] in initial_ids:
                changed = id0 != initial_ids[name[6:]]
                metrics["changed_pixels"] = int(changed.sum())
                metrics["changed_id_agreement"] = float(
                    (ids[changed] == id0[changed]).mean()
                )
            report["views"][name] = metrics
            Image.fromarray(expected).save(folder / f"{name}-cpu.png")
            Image.fromarray(rgb).save(folder / f"{name}-npu.png")
            print(name, metrics, flush=True)
            return id0, ids, expected, rgb

        def item(part):
            return model.geom(f"/World/Inventory/{part}/Visual/ShippingLabel").id

        top = item("top_1/Item_0_0")
        close = free_camera(
            {
                "lookat": data.geom_xpos[top].copy(),
                "distance": 0.32,
                "azimuth": 90,
                "elevation": -24,
            }
        )
        id0, ids, cpu, rgb = capture("label", close, 320, 240)
        region = (id0 == top) & (ids == top)
        yy, xx = np.where(region)
        crop = np.s_[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]

        def crop_error(other):
            return float(
                np.abs(rgb[crop].astype(int) - other.astype(int))[region[crop]].mean()
            )

        report["label"] = {
            "pixels": int(region.sum()),
            "mae": crop_error(cpu[crop]),
            "mirror_mae": crop_error(cpu[crop][:, ::-1]),
            "upside_down_mae": crop_error(cpu[crop][::-1]),
        }

        label = item("middle_1/Item_0_0")
        target = data.geom_xpos[label].copy()
        tip = data.geom_xpos[model.geom(ROBOT_ID + "/L_link7::v0").id]
        v = target - tip
        length = np.linalg.norm(v)
        sight = free_camera(
            {
                "lookat": target,
                "distance": length + 0.14,
                "azimuth": np.rad2deg(np.arctan2(v[1], v[0])),
                "elevation": np.rad2deg(np.arcsin(v[2] / length)),
            }
        )
        blocked, blocked_npu, _, _ = capture("arm-blocking", sight, 320, 240)
        joint = model.joint(ROBOT_ID + "::L_joint1").qposadr[0]
        original = data.qpos[joint]
        data.qpos[joint] = original + 0.8
        mujoco.mj_forward(model, data)
        clear, clear_npu, _, _ = capture("arm-clear", sight, 320, 240)
        arm = [g for g in range(model.ngeom) if "/L_link" in model.geom(g).name]
        reveal = np.isin(blocked, arm) & (clear == label)
        report["occlusion"] = {
            "revealed_pixels": int(reveal.sum()),
            "both_ids_correct": int(
                (reveal & (blocked_npu == blocked) & (clear_npu == clear)).sum()
            ),
        }
        data.qpos[joint] = original
        mujoco.mj_forward(model, data)
        views = [("overview", free_camera(OVERVIEW), 640, 480), *sensors]
        for name, cam, w, h in views:
            capture("initial-" + name, cam, w, h)
        # Independently displace a free carton and move the robot from the initial snapshot.
        body = model.geom_bodyid[top]
        data.qpos[model.jnt_qposadr[model.body_jntadr[body]]] += 0.07
        sim.command(
            ROBOT_ID,
            {
                "base": [0.05, -1.05, np.pi / 2],
                "joints": {"L_joint1": 0.12, "R_joint1": -0.12},
            },
        )
        mujoco.mj_step(model, data, nstep=650)
        mujoco.mj_forward(model, data)
        capture("moved-label", close, 320, 240)
        for name, cam, w, h in views:
            capture("moved-" + name, cam, w, h)
        for k, backend in enumerate(("npu", "osmesa")):
            elapsed = []
            durations = {name: [] for name, _, _, _ in sensors}
            worker_stages = {name: [] for name, _, _, _ in sensors}
            for i in range(pairs + 2):
                start = perf_counter()
                for name, cam, w, h in sensors:
                    renderer = get(w, h)[k]
                    begin = perf_counter()
                    channels(renderer, data, cam)
                    if i >= 2:
                        durations[name].append((perf_counter() - begin) * 1000)
                        if backend == "npu":
                            worker_stages[name].append(renderer.last_timing)
                if i >= 2:
                    elapsed.append((perf_counter() - start) * 1000)
            report[backend + "_pair_ms"] = {
                "p50": float(np.median(elapsed)),
                "p95": float(np.percentile(elapsed, 95)),
                "observations": elapsed,
                "pairs_per_s": 1000 * len(elapsed) / sum(elapsed),
                "individual_images_per_s": 2000 * len(elapsed) / sum(elapsed),
            }
            report[backend + "_camera_ms"] = {
                name: {
                    "observations": x,
                    "fps": 1000 * len(x) / sum(x),
                    "p50": float(np.median(x)),
                    "p95": float(np.percentile(x, 95)),
                }
                for name, x in durations.items()
            }
            if backend == "npu":
                report["stages"] = worker_stages
        from OpenGL.GL import GL_RENDERER, glGetString

        report["opengl"] = glGetString(GL_RENDERER).decode()
        (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        print("result", report["label"], report["occlusion"], flush=True)
        if not (
            report["label"]["pixels"] > 100
            and report["label"]["mae"]
            < min(report["label"]["mirror_mae"], report["label"]["upside_down_mae"])
            and reveal.sum() > 100
            and report["occlusion"]["both_ids_correct"] >= 0.98 * reveal.sum()
            and all(
                m["rgb_mae"] < 3
                and m["rgb_p95"] < 10
                and m["id_agreement"] > 0.99
                and m["matched_depth_p95_mm"] < 1
                for m in report["views"].values()
            )
        ):
            raise RuntimeError("inventory image comparison outside acceptance limits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=20)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    measure(args.output, args.pairs)
