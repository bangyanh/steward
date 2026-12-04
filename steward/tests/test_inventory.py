"""Packaged inventory geometry, passive preview and the actuated server embodiment."""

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
        assert not state["paused"] and state["task"] == ""
        assert list(state["robots"]) == [inventory.ROBOT_ID]
        assert state["view"]["lookat"] == inventory.OVERVIEW["lookat"]
        assert len(state["groundTruth"]) == 78
        assert any(box["role"] == "robot" and min(box["size"]) > 0 for box in state["groundTruth"])
        scene = call("GET", f"{url}/wca/scene")
        assert not validate_world(scene)
        robot = next(e for e in scene["entities"] if e["role"] == "robot")
        assert robot["asset"]["id"] == inventory.BODY_ID
        assert len(robot["body"]["links"]) > 2
        port = host.robot_servers[inventory.ROBOT_ID].url
        sensors = call("GET", port + "/sensors/proprioception")
        assert sensors["joints"]["lift"] == pytest.approx(-0.45, abs=0.002)
        assert {"L_joint1", "R_joint1"} <= sensors["joints"].keys()
        assert len(sensors["grippers"]) == 2
        assert {cam["id"] for cam in host.sim.robot_cameras(inventory.ROBOT_ID)} == {"head_camera", "wide_camera"}
        assert call("GET", f"{url}/wca/status")["freezeIdle"]
        host.sim.reset()
        assert len(host.sim.template.entities) == 78
        assert not list((tmp_path / "scenarios").glob("*.json"))
    finally:
        host.stop()


def test_inventory_drives_its_base_arms_and_grippers_independently():
    from steward.inventory.world import InventoryWorld

    sim = InventoryWorld(inventory.scenario()["sceneState"])
    try:
        rid = inventory.ROBOT_ID
        start = sim.proprioception(rid)
        sim.command(rid, {"base": [0.05, -1.05, np.pi / 2],
                          "joints": {"L_joint1": 0.12, "R_joint1": -0.12},
                          "gripper": {g: "close" for g in start["grippers"]}})
        mujoco.mj_step(sim.model, sim.data, nstep=650)
        feedback = sim.proprioception(rid)
        assert feedback["joints"]["L_joint1"] == pytest.approx(0.12, abs=0.02)
        assert feedback["joints"]["R_joint1"] == pytest.approx(-0.12, abs=0.02)
        assert sim._entity_pose(rid)["p"][0] == pytest.approx(0.05, abs=0.01)
        assert all(g["state"] == "closed" and not g["holding"] for g in feedback["grippers"].values())
        sim.command(rid, {"gripper": {"L_link6": "open"}})
        grips = sim.proprioception(rid)["grippers"]
        assert grips["L_link6"]["state"] == "open" and grips["R_link6"]["state"] == "closed"
    finally:
        sim.stop()


def test_inventory_ideal_observations_reach_ego_as_local_tracks():
    from steward.ego.estimator import EgoEstimator
    from steward.inventory.world import InventoryWorld

    scenario = inventory.scenario()
    assert scenario["phase"] == "phase0"
    sim = InventoryWorld(scenario["sceneState"])
    try:
        stock = [e for e in sim.template.entities if e.rigid.root.value == "free"]
        assert len(stock) == 73 and len({e.category.value for e in stock}) == 10
        frame = sim.sensors(inventory.ROBOT_ID)
        detections = frame["detections"]
        assert 0 < len(detections) < len(stock)
        categories = {d["category"] for d in detections}
        assert {"fiber", "ethernet", "carton_small_500g", "storage_rack", "tray_stand", "tray"} <= categories
        estimator = EgoEstimator(sim.template.entity(inventory.ROBOT_ID).to_dict())
        estimator.update(frame)
        tracks = [e for e in estimator.to_scene().entities if e.role == "object"]
        assert {e.category.value for e in tracks} == categories
        assert all(e.id.startswith("e:") and np.isfinite(e.pose.value["p"]).all() for e in tracks)
        target = next(t for t in estimator.tracks.values() if t.category == "test_leads")
        estimator.mark_held(target.id, gripper="L_link6", at=target.pos.tolist())
        frame["stamp"] += 0.1
        frame["grippers"]["L_link6"].update(state="closed", holding=True)
        estimator.update(frame)
        assert estimator.tracks[target.id].held
    finally:
        sim.stop()


@pytest.mark.parametrize(("side", "category", "world_id"), [
    ("R", "rf_coax", "w:middle_2/Item_0_0"),
    ("L", "test_leads", "w:middle_0/Item_0_0"),
])
def test_visible_bag_is_supported_by_finger_contacts_after_withdrawal(side, category, world_id):
    from dataclasses import replace

    from steward.ego.bodies import prepare_body
    from steward.ego.estimator import EgoEstimator
    from steward.ego.piper_arm import PiperArm
    from steward.inventory.grasp import plan_pick
    from steward.inventory.world import InventoryWorld

    rid = inventory.ROBOT_ID
    sim = InventoryWorld(inventory.scenario()["sceneState"])
    try:
        sim.step(500)
        estimator = EgoEstimator(sim.template.entity(rid).to_dict())
        estimator.update(sim.sensors(rid))
        bags = [e for e in estimator.to_scene().entities if e.category.value == category
                and (e.pose.value["p"][0] > 0 if side == "R" else e.pose.value["p"][0] < -.6)]
        assert bags
        target = min(bags, key=lambda e: e.pose.value["p"][1])
        setup = prepare_body(inventory.BODY_ID)
        arm = PiperArm(setup.model, replace(setup.arm.config, arm=side))
        plan = plan_pick(arm, target)
        body = sim._root_body(world_id)
        initial = sim.data.xpos[body].copy()

        def move(command, seconds):
            sim.command(rid, arm.command(command))
            sim.step(round(seconds / sim.timestep))

        move({"fingerTravel": plan["fingerTravel"]}, .5)
        move({"base": [*plan["dock"], plan["yaw"]]}, 2.)
        move({"columnPosition": plan["column"]}, 2.)
        for waypoint in plan["contactWaypoints"]:
            move({"armJoints": waypoint["joints"], "columnPosition": waypoint["column"],
                  "jointTransitionS": waypoint["seconds"]}, waypoint["seconds"])
            if waypoint["stage"] == "pinch":
                sim.step(250)
                move({"gripper": "close"}, 2.)
        sim.step(1000)
        start_hold = sim.data.xpos[body].copy()
        for _ in range(130):
            sim.step(50)
            grip = sim.proprioception(rid)["grippers"][side + "_link6"]
            assert grip["holding"] and grip["contactInstance"] == plan["instance"]
            assert min(grip["contactForcesN"]) > .1 and grip["otherContactN"] < .1
            assert np.linalg.norm(sim.data.xpos[body] - start_hold) < .02
        delta = sim.data.xpos[body] - initial
        assert delta[2] > .10 and delta[1] < -.15
        assert sim.status()["robots"][rid]["holding"] == world_id
        assert sim.model.neq == 0 and sim.robots[rid].attached is None
        assert not sim.data.xfrc_applied.any() and not sim.data.qfrc_applied.any()
        assert not any(warning.number for warning in sim.data.warning)
        move({"gripper": "open"}, 1.)
        assert not sim.proprioception(rid)["grippers"][side + "_link6"]["holding"]
        assert sim.data.xpos[body, 2] < start_hold[2] - .05
    finally:
        sim.stop()
