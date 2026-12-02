"""Inventory model composition and passive dynamics."""

from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

from steward import inventory


def test_inventory_asset_paths_stay_inside_the_package():
    folder = Path(inventory.__file__).parent
    for xml in folder.glob("*.xml"):
        for node in ElementTree.parse(xml).iterfind(".//*[@file]"):
            path = Path(node.attrib["file"])
            assert not path.is_absolute()
            assert (folder / path).resolve().is_relative_to(folder)
            assert (folder / path).is_file()


def test_inventory_composes_the_standalone_robot_and_loose_stock():
    model = inventory.load_model()
    robot_path = Path(inventory.__file__).with_name("robot.xml")
    robot = mujoco.MjModel.from_xml_path(str(robot_path))
    assert robot.njnt == 28
    for i in range(robot.njnt):
        joint = robot.joint(i)
        np.testing.assert_array_equal(model.joint(joint.name).range, joint.range)

    stock = [model.joint(i) for i in range(model.njnt)
             if model.body(model.jnt_bodyid[i]).name.startswith("/World/Inventory/")]
    assert len(stock) == 73
    assert all(joint.type.item() == mujoco.mjtJoint.mjJNT_FREE for joint in stock)
    assert model.njnt == robot.njnt + len(stock)
    assert model.nu == 0

    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=1000)
    assert data.time == pytest.approx(2.0)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    assert all(warning.number == 0 for warning in data.warning)


def test_inventory_episode_exposes_the_native_model_in_the_world_console(tmp_path):
    from steward.net import call
    from steward.scene.validate import validate_world
    from steward.world.server import StewardHost

    host = StewardHost(tmp_path, scenario="inventory", dispatch_task=True, freeze_idle=True).start()
    try:
        url = host.wca.url
        catalog = call("GET", f"{url}/scenarios")["catalog"]
        assert next(entry for entry in catalog if entry["name"] == "inventory")["fixedBody"]
        state = call("GET", f"{url}/console/state")
        assert state["paused"] and state["task"] == "" and not state["robots"]
        assert state["view"]["lookat"] == inventory.OVERVIEW["lookat"]
        assert len(state["groundTruth"]) == 74
        assert any(box["role"] == "robot" and min(box["size"]) > 0 for box in state["groundTruth"])
        scene = call("GET", f"{url}/wca/scene")
        assert not validate_world(scene)
        robot = next(e for e in scene["entities"] if e["role"] == "robot")
        assert sum(j["type"]["value"] != "fixed" for j in robot["body"]["joints"]) == 28
        assert host.sim.model.ngeom == 2595
        assert not host.robot_servers and not host.ego_apis
        assert not call("GET", f"{url}/wca/status")["freezeIdle"]
    finally:
        host.stop()
