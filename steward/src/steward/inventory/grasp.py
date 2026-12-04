"""Contact pick from a visible upright bag's oriented box and the Piper kinematics."""

import math

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from steward.ego.motion_errors import SkillFailed
from steward.math3d import matrix_from_quat


def plan_pick(arm, target):
    """Plan an upper-edge pinch with jaws across the thin axis of the bag."""
    obs = target.state_vars["idealInstance"].value
    size = np.asarray(obs["size"])
    rot = matrix_from_quat(obs["q"])
    if target.category.value in ("wall", "storage_rack", "tray_stand", "tray"):
        raise ValueError("the selected warehouse fixture is fixed")
    if size[1] > .075 or size[1] >= min(size[0], size[2]) or rot[2, 2] < .85:
        raise ValueError("the observed item has no supported upright thin-bag grip")
    center = np.asarray(target.pose.value["p"])
    forward = rot[:2, 1].copy()
    forward /= np.linalg.norm(forward)
    right = np.array([forward[1], -forward[0]])
    side = arm.config.arm
    # Both imported wrists have the same joint axes. Keep the grip to the
    # right of either shoulder for clearance during the upper-edge approach.
    lateral = .47 if side == "R" else -.14
    dock = center[:2] - .89 * forward - lateral * right
    yaw = math.atan2(forward[1], forward[0])
    # Pinch below the upper seam. The contact depth is measured on the USD jaw mesh.
    pinch = center + rot[:, 2] * (size[2] / 2 - .025)
    tool = rot @ np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    model = arm.ik.model
    data = mujoco.MjData(model)
    names = arm.ik.joint_names(side)
    joints = [model.joint(f"w:robot::{name}") for name in names]
    coords = [int(j.qposadr.item()) for j in joints]
    low, high = np.array([j.range for j in joints]).T
    wrist = model.body(f"w:robot/{side}_link6").id
    column = -.30 + float(center[2] - 1.082)
    if not -.60 <= column <= 0:
        raise ValueError("bag height exceeds the column workspace")
    for name, value in zip(("root_x", "root_y", "root_yaw", "lift"), (*dock, yaw, column)):
        data.qpos[model.joint(f"w:robot::{name}").qposadr] = value
    seed = np.array([-.4 if side == "R" else .4, 2.16, -1.61, .13, .88, 1.1])
    waypoints = []
    for label, offset, seconds in [
        ("approach", np.r_[-.03 * forward, .12], 4.),
        ("pinch", np.zeros(3), 3.),
        ("lift", np.r_[(-.045 if side == "L" else 0.) * forward, .18], 3.),
        ("withdraw", np.r_[-.20 * forward, .18], 3.),
    ]:
        lift_column = column + (.04 if label in ("lift", "withdraw") else 0.)
        if lift_column > 0:
            raise ValueError("insufficient column travel for the trial lift")
        data.qpos[model.joint("w:robot::lift").qposadr] = lift_column
        goal = pinch + offset

        def residual(q):
            data.qpos[coords] = q
            mujoco.mj_kinematics(model, data)
            axes = data.xmat[wrist].reshape(3, 3)
            tip = data.xpos[wrist] + .115 * axes[:, 2]
            return np.r_[tip - goal, .15 * Rotation.from_matrix(tool @ axes.T).as_rotvec()]

        result = least_squares(residual, np.clip(seed, low, high), bounds=(low, high))
        if np.linalg.norm(result.fun) > .004:
            raise ValueError(f"bag {label} waypoint exceeds the {side} arm workspace")
        seed = result.x
        waypoints.append({"stage": label, "seconds": seconds, "column": lift_column, "joints": dict(zip(names, seed.tolist()))})
    return {"target": target.id, "targetP": center.tolist(), "dock": dock.tolist(), "yaw": yaw,
            "instance": obs["id"], "fingerTravel": min(.05, size[1] + .001), "column": column, "contactWaypoints": waypoints}


def execute_pick(executor, job, plan):
    """Track joint waypoints and verify two loaded contacts throughout the final hold."""
    def grip_ok(state):
        g = state["gripper"]
        return g.get("holding") and g.get("contactInstance") == plan["instance"]

    executor._command({"gripper": "open"})
    executor._command({"fingerTravel": plan["fingerTravel"]})
    if not plan.get("directApproach"):
        executor._drive(job, plan["path"], plan["yaw"])
    executor._translate_to(*plan["dock"], plan["yaw"], tol=.015)
    executor._command({"columnPosition": plan["column"]})
    executor._wait(2.)
    for wp in plan["contactWaypoints"]:
        state = executor._state()
        start = state["stamp"]
        executor._command({"columnPosition": wp["column"], "armJoints": wp["joints"],
                           "jointTransitionS": wp["seconds"]})
        try:
            while state["stamp"] - start < wp["seconds"]:
                state = executor._tick()
                if wp["stage"] in ("lift", "withdraw") and not grip_ok(state):
                    raise SkillFailed("lost bilateral contact with the selected bag")
        except Exception:
            latest = executor._state()
            if latest.get("episode") != state.get("episode"):
                raise
            state = latest
            executor._command({"columnPosition": state["columnPosition"],
                               "armJoints": {k: state["joints"][k] for k in wp["joints"]}})
            raise
        if wp["stage"] == "pinch":
            executor._wait(.5)
            executor._command({"gripper": "close"})
            executor._wait(2.)
            if not grip_ok(executor._state()):
                executor._command({"gripper": "open"})
                raise SkillFailed("the selected bag is not between both fingers")
            executor._mark_held(plan["target"])
        job.log.append(wp["stage"])
    start = executor._state()["stamp"]
    while True:
        state = executor._tick()
        if not grip_ok(state) or state["gripper"]["otherContactN"] > .1:
            raise SkillFailed("bag lost contact or is still supported during the hold")
        if state["stamp"] - start >= 13.:
            break
    job.message = f"holding {plan['target']} after 13 s of unsupported bilateral contact"
