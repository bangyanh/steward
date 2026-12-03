"""Verify the opt-in inventory CLI, console JPEG, overview and both HTTP RGB-D cameras."""

import argparse
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image


def verify(folder, root):
    log = root / "service.log"
    record = {}
    opener = build_opener(ProxyHandler({}))

    def get(url, body=None):
        payload = json.dumps(body).encode() if body is not None else None
        with opener.open(
            Request(url, data=payload, headers={"Content-Type": "application/json"}),
            timeout=90,
        ) as response:
            return response.read(), response.headers

    with log.open("w") as output:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "steward_npu",
                "--root",
                str(root),
                "world",
                "--scenario",
                "inventory",
                "--wca-port",
                "0",
                "--robot-port",
                "0",
                "--freeze-idle",
            ],
            stdout=output,
            stderr=output,
            start_new_session=True,
        )
        try:
            end = time.monotonic() + 150
            while time.monotonic() < end:
                addr = next(
                    (
                        json.loads(s)
                        for s in log.read_text().splitlines()
                        if s.startswith('{"console"')
                    ),
                    None,
                )
                if addr:
                    break
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text())
                time.sleep(0.2)
            else:
                raise TimeoutError(log.read_text())
            robot = next(iter(addr["robots"].values()))
            assert len(get(addr["console"])[0]) > 1000
            for name, w, h in (("head_camera", 320, 240), ("wide_camera", 480, 360)):
                start = time.monotonic()
                data, _ = get(robot + "/sensors/rgbd?camera=" + name)
                with np.load(io.BytesIO(data), allow_pickle=False) as packet:
                    rgb = packet["rgb"]
                    depth = packet["depth"]
                    assert (
                        rgb.shape == (h, w, 3)
                        and depth.shape == (h, w)
                        and np.any(depth)
                        and rgb.std() > 5
                    )
                    assert "mask" in packet and str(packet["camera"]) == name
                    record[name] = {
                        "seconds": time.monotonic() - start,
                        "shape": list(rgb.shape),
                        "keys": list(packet),
                        "nonzero_depth": int(np.count_nonzero(depth)),
                    }
                    Image.fromarray(rgb).save(folder / f"service-{name}.png")
            get(
                addr["wca"] + "/console/view",
                {
                    "camera": {
                        "lookat": [0, -0.3, 1],
                        "distance": 5,
                        "azimuth": 65,
                        "elevation": -20,
                    },
                    "fps": 0.2,
                    "width": 640,
                    "height": 480,
                },
            )
            end = time.monotonic() + 90
            while time.monotonic() < end:
                body, headers = get(addr["wca"] + "/console/frame?view=world")
                if body:
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError("Console JPEG")
            image = Image.open(io.BytesIO(body))
            assert (
                image.size == (640, 480)
                and image.format == "JPEG"
                and np.asarray(image).std() > 5
            )
            (folder / "service-console.jpg").write_bytes(body)
            record["console"] = {
                "size": list(image.size), "render_ms": float(headers["X-Render-Ms"])
            }
            data, headers = get(
                addr["wca"] + "/wca/render?camera=overview&width=320&height=240"
            )
            image = Image.open(io.BytesIO(data))
            assert (
                image.size == (320, 240)
                and image.format == "PNG"
                and np.asarray(image).std() > 5
            )
            (folder / "service-overview.png").write_bytes(data)
            record["overview"] = {
                "size": list(image.size), "content_type": headers["Content-Type"]
            }
            (folder / "service.json").write_text(json.dumps(record, indent=2) + "\n")
            print(record)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="inventory-raster-service-") as root:
        verify(folder, Path(root))
