"""Steward's private connection to an Isaac Sim Python process."""

import os
import socket
import subprocess
import sys
from multiprocessing.connection import Connection
from pathlib import Path

SCENE = Path(__file__).resolve().parents[3] / "assets" / "inventory" / "scene_inventory.usda"
TIMESTEP = 1 / 120


class IsaacError(RuntimeError):
    """The Isaac Sim worker failed and its episode can no longer advance."""


class IsaacProcess:
    """Serialize physics and render requests through a dedicated, host-owned Kit process."""

    def __init__(self, python, log_path=None):
        if sys.platform != "linux":
            raise IsaacError("The Steward Isaac Sim backend requires Linux")
        if not SCENE.is_file():
            raise IsaacError(f"Inventory USD stage is missing: {SCENE}")
        self.log_path = log_path
        self.process = None
        env = dict(os.environ)
        if env.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
            raise IsaacError("Set OMNI_KIT_ACCEPT_EULA=YES after accepting the NVIDIA Isaac Sim license")
        # The Isaac interpreter supplies its own native libraries and Python packages.
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        parent, child = socket.socketpair()
        with parent, child:
            program = Path(__file__).with_name("isaac_worker.py")
            log = None
            try:
                if log_path:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log = log_path.open("ab")
                self.process = subprocess.Popen(
                    [python, "-u", str(program), str(child.fileno()), str(SCENE), str(TIMESTEP)],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT if log else None,
                    pass_fds=(child.fileno(),))
                self.connection = Connection(parent.detach())
            except OSError as error:
                raise IsaacError(f"Cannot launch Isaac Sim using {python}: {error}") from error
            finally:
                if log is not None:
                    log.close()
        try:
            self.description = self._receive("startup", 120)
        except BaseException:
            self.close()
            raise

    def _failure(self, method, detail):
        self.close()
        log = f" See {self.log_path}." if self.log_path else ""
        return IsaacError(f"Isaac Sim {method} failed: {detail}.{log}")

    def _receive(self, method, timeout):
        try:
            if not self.connection.poll(timeout):
                raise self._failure(method, "worker timed out")
            ok, result = self.connection.recv()
        except (EOFError, OSError) as error:
            raise self._failure(method, "worker disconnected") from error
        if not ok:
            raise self._failure(method, result)
        return result

    def call(self, method, *args):
        """Return the worker result or close the unusable process and raise IsaacError."""
        try:
            self.connection.send((method, args))
        except (OSError, ValueError) as error:
            raise self._failure(method, "worker disconnected") from error
        return self._receive(method, 30)

    def close(self):
        """Close the private connection and reap the worker, terminating a stuck Kit shutdown."""
        if self.process is None:
            return
        self.connection.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None


def view(python):
    """Open the standalone USD stage in the Isaac Sim viewer."""
    if sys.platform != "linux":
        raise IsaacError("The Steward Isaac Sim viewer requires Linux")
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise IsaacError("Set OMNI_KIT_ACCEPT_EULA=YES after accepting the NVIDIA Isaac Sim license")
    worker = Path(__file__).with_name("isaac_worker.py")
    env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTHONHOME")}
    try:
        return subprocess.call([python, str(worker), "--view", str(SCENE)], env=env)
    except OSError as error:
        raise IsaacError(f"Cannot launch Isaac Sim using {python}: {error}") from error
