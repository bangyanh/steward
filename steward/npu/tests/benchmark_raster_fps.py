"""Time individual RGB sensors, the RGB-D pair and the console JPEG producer."""

import argparse
import hashlib
import io
import json
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter, sleep

import mujoco
import numpy as np
from benchmark_inventory_raster import channels
from PIL import Image
from steward.glrender import close_renderer
from steward.inventory import OVERVIEW, ROBOT_ID, scenario
from steward.inventory.world import InventoryWorld
from steward.viewloop import MAX_FPS, ViewLoop, ViewSettings
from steward.world.world_view import WorldViewRenderer
from steward_npu.renderer.dynamic_renderer import install, shutdown_worker

parser = argparse.ArgumentParser()
parser.add_argument("backend", choices=["npu", "cpu", "npu_tex"])
parser.add_argument("output", type=Path)
parser.add_argument("--offsamples", type=int, choices=[0, 4], default=4)
args = parser.parse_args()
count, warm = 20, 2


def stats(d):
    return {
        "count": len(d),
        "total_s": sum(d),
        "fps": len(d) / sum(d),
        "p50_ms": 1000 * np.median(d),
        "p95_ms": 1000 * np.percentile(d, 95),
        "samples_s": d,
    }


def timed(fn):
    for _ in range(warm):
        fn()
    times = []
    prev = perf_counter()
    for _ in range(count):
        output = fn()
        now = perf_counter()
        times.append(now - prev)
        prev = now
    return stats(times), output


def record(key, stats_):
    report["measurements"][key] = stats_
    print(
        args.backend,
        key,
        round(stats_["fps"], 3),
        "in",
        round(stats_["total_s"], 2),
        "s",
        flush=True,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if args.backend == "npu":
    os.environ["STEWARD_RENDER_BACKEND"] = "npu_dynamic"
    install(inventory=True)
elif args.backend == "npu_tex":
    from steward_npu.renderer_tex.tex_renderer import install, shutdown_worker

    os.environ["STEWARD_RENDER_BACKEND"] = "npu_tex"
    install()
with ExitStack() as stack:
    stack.callback(shutdown_worker)
    sim = InventoryWorld(scenario()["sceneState"])
    stack.callback(sim.stop)
    m = sim.model
    m.vis.quality.offsamples = args.offsamples
    state = hashlib.sha256(
        sim.data.qpos.tobytes() + sim.data.qvel.tobytes()
    ).hexdigest()
    report = {
        "backend": args.backend,
        "samples": count,
        "warmups": warm,
        "offsamples": args.offsamples,
        "npu_device": os.environ.get("NPU_DEVICE") if args.backend != "cpu" else None,
        "mujoco": mujoco.__version__,
        "frozen_initial_state": state,
        "measurements": {},
    }
    cameras = []
    for sensor in sim.robot_cameras(ROBOT_ID):
        name = sensor["id"]
        w = sensor["intrinsics"]["width"]
        h = sensor["intrinsics"]["height"]
        r = mujoco.Renderer(m, h, w)
        stack.callback(close_renderer, r)
        cam = sim.robot_camera_name(ROBOT_ID, name)
        cameras.append((r, cam))

        def single(r=r, cam=cam):
            r.update_scene(sim.data, cam)
            return r.render().copy()

        st, arr = timed(single)
        assert arr.shape == (h, w, 3) and arr.std() > 5
        if args.backend == "cpu":
            from OpenGL.GL import GL_RENDERER, glGetString

            report["renderer"] = glGetString(GL_RENDERER).decode()
            assert "llvmpipe" in report["renderer"].lower()
        elif args.backend == "npu_tex":
            assert r.last_timing["worker"]["worker_s"] > 0
        else:
            assert r.last_timing["worker_s"] > 0
        st["size"] = [w, h]
        st["rgb_mean"] = float(arr.mean())
        record(name, st)

    def pair():
        return [channels(r, sim.data, cam) for r, cam in cameras]

    st, outputs = timed(pair)
    for rgb, depth, ids in outputs:
        assert (
            rgb.shape[:2] == depth.shape == ids.shape
            and np.isfinite(depth).all()
            and (ids >= 0).any()
        )
    record("rgbd_id_pair", st)

    renderer = WorldViewRenderer(lambda: sim)
    timestamps = []

    def render(settings):
        frame = renderer.render(settings)
        timestamps.append(perf_counter())
        return frame

    loop = ViewLoop("inventory-fps", render, renderer.close)
    loop.configure(ViewSettings(OVERVIEW, MAX_FPS, 640, 480))
    loop.start()
    try:
        last = None
        deadline = perf_counter() + 600
        while len(timestamps) < warm + count or last is None:
            f = loop.latest()
            if f is not None:
                last = f
            if loop.error:
                raise RuntimeError(loop.error)
            if perf_counter() > deadline:
                raise TimeoutError("world view")
            sleep(0.025)
        st = stats(np.diff(timestamps[warm - 1 : warm + count]).tolist())
        img = np.asarray(Image.open(io.BytesIO(last.image)))
        assert img.shape == (480, 640, 3) and img.std() > 5
        st.update(size=[640, 480], requested_fps=MAX_FPS, rgb_mean=float(img.mean()))
        record("console_jpeg", st)
    finally:
        loop.stop(timeout=45)
    assert (
        hashlib.sha256(sim.data.qpos.tobytes() + sim.data.qvel.tobytes()).hexdigest()
        == state
    )
