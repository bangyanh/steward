"""Measure matched pixel-centre depth/ID workloads on the same inventory poses."""

import argparse
import json
import os
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from steward.inventory import OVERVIEW, ROBOT_ID, scenario
from steward.inventory.world import InventoryWorld
from steward.world.sim import free_camera
from steward_npu.renderer.dynamic_renderer import (
    DynamicNpuRenderer,
    _request,
    start_worker,
)
from steward_npu.renderer.inventory_scene import appearance, frame, meshes


@contextmanager
def worker(ray_source=None):
    if ray_source:
        env = os.environ.copy()
        env.update(
            ASCEND_RT_VISIBLE_DEVICES=env["NPU_DEVICE"],
            PYTHONPATH=str(ray_source.resolve()) + os.pathsep + env["PYTHONPATH"],
        )
        proc = subprocess.Popen(
            [env["STEWARD_NPU_PYTHON"], "-m", "steward_npu.renderer.render_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
    else:
        proc = start_worker()
    try:
        yield proc
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def ask(proc, **kw):
    reply = _request(proc, kw)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


def measure(args):
    report = {"pairs": args.pairs, "warmups": 2, "views": {}, "pair_timing": {}}
    sim = InventoryWorld(scenario()["sceneState"])
    m, d = sim.model, sim.data
    m.vis.quality.offsamples = 0
    with ExitStack() as stack:
        stack.callback(sim.stop)
        assets = meshes(m)
        raster = stack.enter_context(worker())
        report["raster"] = ask(
            raster,
            operation="raster_init",
            meshes=assets,
            appearance=appearance(m, assets),
            quads=m.vis.quality.numquads,
            slices=m.vis.quality.numslices,
        )
        modes = ["raster_depth", "hybrid_depth", "osmesa"]
        if args.ray_source:
            ray = stack.enter_context(worker(args.ray_source))
            report["ray"] = ask(
                ray,
                operation="inventory_init",
                meshes=assets,
                tile=8,
                pair_budget=524288,
            )
            modes.append("ray_depth")
        views = [
            (
                s["id"],
                sim.robot_camera_name(ROBOT_ID, s["id"]),
                s["intrinsics"]["width"],
                s["intrinsics"]["height"],
            )
            for s in sim.robot_cameras(ROBOT_ID)
        ]
        views.append(("overview", free_camera(OVERVIEW), 320, 240))
        cameras = {}
        for name, cam, w, h in views:
            meta, gl = DynamicNpuRenderer(m, h, w), mujoco.Renderer(m, h, w)
            cameras[name] = (meta, gl, cam)
            stack.callback(meta.close)
            stack.callback(gl.close)

        def capture(name, mode):
            meta, gl, cam = cameras[name]
            if mode == "osmesa":
                gl.update_scene(d, cam)
                gl.enable_depth_rendering()
                z = gl.render().copy()
                gl.disable_depth_rendering()
                gl.enable_segmentation_rendering()
                ids = gl.render()[..., 0].copy()
                gl.disable_segmentation_rendering()
                return z, ids
            meta.update_scene(d, cam)
            snapshot = frame(meta, m)
            if mode == "ray_depth":
                reply = ask(ray, operation="inventory_depth", frame=snapshot)
                return reply["depth"], reply["ids"]
            _, z, seg = ask(
                raster,
                operation=mode,
                frame=snapshot,
                geom_type=int(mujoco.mjtObj.mjOBJ_GEOM),
            )["buffers"]
            return z, seg[..., 0]

        for pose in ("initial", "moved"):
            if pose == "moved":
                sim.command(
                    ROBOT_ID,
                    {
                        "base": [0.05, -1.05, np.pi / 2],
                        "joints": {"L_joint1": 0.12, "R_joint1": -0.12},
                    },
                )
                mujoco.mj_step(m, d, nstep=650)
                mujoco.mj_forward(m, d)
            for name, *_ in views:
                z0, id0 = capture(name, "osmesa")
                for mode in modes:
                    if mode == "osmesa":
                        continue
                    z, ids = capture(name, mode)
                    matching = (id0 >= 0) & (id0 == ids)
                    report["views"][f"{pose}-{name}-{mode}"] = {
                        "id_agreement": float((ids == id0).mean()),
                        "depth_p95_mm": float(
                            np.percentile(abs(z[matching] - z0[matching]), 95) * 1000
                        ),
                    }
        for mode in modes:
            times = []
            for i in range(args.pairs + 2):
                begin = perf_counter()
                for name, *_ in views[:2]:
                    capture(name, mode)
                if i >= 2:
                    times.append(perf_counter() - begin)
            report["pair_timing"][mode] = {
                "pairs_per_s": len(times) / sum(times),
                "p50_s": float(np.median(times)),
                "p95_s": float(np.percentile(times, 95)),
                "observations_s": times,
            }
            print(mode, report["pair_timing"][mode], flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not all(
        x["id_agreement"] > 0.99 and x["depth_p95_mm"] < 1
        for x in report["views"].values()
    ):
        raise RuntimeError("Geometry outside acceptance limits")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--ray-source",
        type=Path,
        help="Optional source directory of the inventory ray-casting worker",
    )
    p.add_argument("--pairs", type=int, default=20)
    args = p.parse_args()
    if args.pairs < 1:
        p.error("pairs must be positive")
    measure(args)
