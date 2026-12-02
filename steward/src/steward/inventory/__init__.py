"""Packaged MuJoCo inventory scene and dual-Piper robot."""

from pathlib import Path

import mujoco


SCENARIO_NAME = "inventory"
BODY_LABEL = "双 Piper（库存场景）"
SCENE_PATH = Path(__file__).with_name("scene.xml")
OVERVIEW = {"lookat": [0, -0.3, 1], "distance": 5, "azimuth": 65, "elevation": -20}


def load_model() -> mujoco.MjModel:
    """Load a fresh inventory world with the robot at its imported pose."""
    return mujoco.MjModel.from_xml_path(str(SCENE_PATH))
