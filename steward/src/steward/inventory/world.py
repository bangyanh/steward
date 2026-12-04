"""The packaged inventory MJCF running on the Steward world clock."""

import json
from xml.etree import ElementTree

import mujoco
import numpy as np

from steward.inventory import OVERVIEW, ROBOT_ID, SCENE_PATH
from steward.scene.extent import Obb
from steward.scene.mjcf import EntityNames, build_mjcf
from steward.scene.schema import Entity, Link, RigidTree, SceneState, exact, pose
from steward.world.sim import EditError, WorldSim, _finger_joints, color_name


class InventoryWorld(WorldSim):
    """Simulate the imported model and expose its bodies to the console and World State."""

    def _compile_scene(self, scene_dict: dict) -> dict:
        self.template = SceneState.from_dict(scene_dict)
        self.build = build_mjcf(self.template, timestep=self.timestep, appearance=self.appearance)
        robot_xml = ElementTree.fromstring(self.build.xml)
        room = ElementTree.parse(SCENE_PATH).getroot()
        room.remove(room.find("include[@file='robot.xml']"))
        for node in room.findall("asset/*[@file]"):
            node.set("file", str(SCENE_PATH.parent / node.attrib["file"]))
        for body in room.findall(".//body[joint]"):
            joint = body.find("joint[@type='free']")
            if joint is not None:
                joint.set("name", body.attrib["name"] + "::free")
        world = room.find("worldbody")
        fixtures = {"wall": ("/World/Static/Wall/",), "storage_rack": ("/World/Static/Rack/", "/World/Bins/", "/World/InventoryFixtures/"),
                    "tray_stand": ("/World/Task/Pedestal/",), "tray": ("/World/Task/Tray/",)}
        for category, prefixes in fixtures.items():
            fixture = ElementTree.SubElement(world, "body", name=category)
            for geom in world.findall("geom"):
                if geom.get("name", "").startswith(prefixes):
                    world.remove(geom)
                    fixture.append(geom)
        room.find("worldbody").extend(robot_xml.findall("worldbody/body"))
        room.find("asset").extend(robot_xml.findall("asset/*"))
        for tag in ("actuator", "contact", "equality"):
            section = robot_xml.find(tag)
            if section is not None:
                room.append(section)
        names = self.build.names[ROBOT_ID]
        # Each jaw can stall independently against a bag. The USD mimic joint
        # otherwise transmits the primary servo's effort through an equality.
        for side in ("L", "R"):
            lead, follower = (f"{side}_joint{i}" for i in (7, 8))
            second = names.joints[follower]
            eq = room.find("equality")
            eq.remove(eq.find(f"joint[@joint1='{second}']"))
            actuator = room.find("actuator")
            actuator.find(f"position[@joint='{names.joints[lead]}']").attrib.update(kp="800", forcerange="-30 30")
            ElementTree.SubElement(actuator, "position", name=second, joint=second,
                                   kp="800", forcerange="-30 30", ctrlrange="-0.05 0")
            names.actuators[follower] = names.actuator_joints[follower] = second
        self.build.xml = ElementTree.tostring(room, encoding="unicode")
        self.model = self.build.compile()
        prepare_model = getattr(mujoco.Renderer, "prepare_model", None)
        if prepare_model is not None:
            prepare_model(self.model)
        self.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        self.model.opt.impratio = 100
        self._servo_ramps = {}
        self._instance_ids = {}
        self._stock_bodies = {}
        self.timestep = self.model.opt.timestep
        names = self.build.names[ROBOT_ID]
        bodies = [self.model.body(name).id for name in names.bodies.values()]
        self._geom_ids = {ROBOT_ID: np.flatnonzero(np.isin(self.model.geom_bodyid, bodies))}
        stock = json.loads(SCENE_PATH.with_name("stock.json").read_text())
        for i in range(1, self.model.nbody):
            body = self.model.body(i)
            if body.name in fixtures:
                location = category = body.name
                root = "fixed"
                joints = []
            elif body.name.startswith("/World/Inventory/"):
                location = body.name.removeprefix("/World/Inventory/")
                category = stock.pop(location)
                self._stock_bodies[i] = f"w:{location}"
                root = "free"
                joints = [body.name + "::free"]
            else:
                continue
            eid = f"w:{location}"
            tree = RigidTree(exact(root), [Link(body.name, location.rsplit("/", 1)[-1])])
            self.template.entities.append(Entity(eid, "object", exact(category),
                                                 exact(pose(body.pos, body.quat)), tree))
            self.build.names[eid] = EntityNames(root_joints=joints, bodies={body.name: body.name})
            self._geom_ids[eid] = np.flatnonzero(self.model.geom_bodyid == i)
        if stock:
            raise ValueError(f"inventory catalogue contains missing bodies: {sorted(stock)}")
        return {}

    def _ideal_metadata(self, ent, relative_pose, obb):
        token = self._instance_ids.setdefault(ent.id, len(self._instance_ids) + 1)
        return {"idealInstance": token, "pose": relative_pose, "size": obb.size}

    def _ramp(self, actuator, target, duration):
        aid = self.model.actuator(actuator).id
        self._servo_ramps[aid] = (self.time, duration, self.data.ctrl[aid], target)

    def _set_fingers(self, rs, gripper_link, closed):
        names = self.build.names[rs.entity_id]
        for joint, shut, opened in _finger_joints(self.template.entity(rs.entity_id), gripper_link):
            self._ramp(names.actuators[joint], shut if closed else opened, 1.5 if closed else .5)

    def command(self, robot_id, cmd):
        with self.lock:
            names = self.build.names[robot_id]
            duration = cmd.get("jointTransitionS")
            joints = cmd.get("joints", {})
            if duration is not None and (not np.isfinite(duration) or duration <= 0):
                raise ValueError("jointTransitionS must be finite and positive")
            if joints:
                # Validate the whole set before changing any servo.
                actuators = {names.actuators[k]: v for k, v in joints.items()}
                for name in actuators:
                    self._servo_ramps.pop(self.model.actuator(name).id, None)
                if duration is not None:
                    for name, value in actuators.items():
                        aid = self.model.actuator(name).id
                        if self.model.actuator_ctrllimited[aid]:
                            value = np.clip(value, *self.model.actuator_ctrlrange[aid])
                        self._ramp(name, value, duration)
                    cmd = {**cmd, "joints": {}}
            return super().command(robot_id, cmd)

    def _drive_handles(self):
        for aid, (start, duration, initial, target) in list(self._servo_ramps.items()):
            u = min(1., (self.time - start) / duration)
            self.data.ctrl[aid] = initial + (target - initial) * u * u * (3. - 2. * u)
            if u >= 1.:
                del self._servo_ramps[aid]

    def _try_attach(self, rs, g, gripper_link):
        """Closing in the inventory world only drives the two finger servos."""

    def _contact_feedback(self, robot_id, frame, *, world_ids=False):
        names = self.build.names[robot_id]
        for lid, grip in frame["grippers"].items():
            grip.update(holding=False, contactForcesN=[0., 0.])
            if grip["state"] != "closed":
                continue
            fingers = [self.model.body(names.bodies[lid[:-1] + i]).id for i in ("7", "8")]
            forces = {}
            for i, contact in enumerate(self.data.contact):
                a, b = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
                if a not in self._stock_bodies and b not in self._stock_bodies:
                    continue
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, i, force)
                for stock, other in ((a, b), (b, a)):
                    if stock in self._stock_bodies:
                        by_link = forces.setdefault(stock, [0., 0., 0.])
                        by_link[fingers.index(other) if other in fingers else 2] += float(force[0])
            pinched = [(body, values) for body, values in forces.items() if min(values[:2]) > .1]
            if len(pinched) == 1:
                body, (left, right, support) = pinched[0]
                grip.update(holding=True, contactForcesN=[left, right], otherContactN=support)
                if world_ids:
                    grip["holdingEntity"] = self._stock_bodies[body]
                if self.perception.mode != "rgbd":
                    grip["contactInstance"] = self._instance_ids.get(self._stock_bodies[body])
        return frame

    def sensors(self, robot_id):
        with self.lock:
            frame = super().sensors(robot_id)
            if "detections" in frame:
                frame["idealInstances"] = True
            return self._contact_feedback(robot_id, frame)

    def proprioception(self, robot_id):
        with self.lock:
            return self._contact_feedback(robot_id, super().proprioception(robot_id))

    def status(self):
        with self.lock:
            status = super().status()
            for rid, robot in status["robots"].items():
                self._contact_feedback(rid, robot, world_ids=True)
                for grip in robot["grippers"].values():
                    grip["holding"] = grip.pop("holdingEntity", None)
                robot["holding"] = next((g["holding"] for g in robot["grippers"].values() if g["holding"]), None)
            return status

    def _appearance(self, ent, links):
        if ent.role != "object":
            return super()._appearance(ent, links)
        # The imported stock has separate visible materials and invisible collision shells.
        ids = self._geom_ids[ent.id]
        materials = self.model.geom_matid[ids]
        visible = ids[(materials >= 0) & (self.model.mat_rgba[materials, 3] > 0)]
        if not len(visible):
            return super()._appearance(ent, links)
        largest = visible[np.argmax(self.model.geom_rbound[visible])]
        rgba = self.model.mat_rgba[self.model.geom_matid[largest]]
        return color_name(rgba), float(rgba[3])

    def entity_obb(self, entity_id: str, links: list[str] | None = None) -> Obb:
        """Bounds of the native mesh and primitive geoms in the entity root frame."""
        with self.lock:
            ids = self._geom_ids[entity_id]
            if links is not None:
                bodies = [self.model.body(self.build.names[entity_id].bodies[name]).id for name in links]
                ids = ids[np.isin(self.model.geom_bodyid[ids], bodies)]
            root = self._root_body(entity_id)
            rotation = self.data.xmat[root].reshape(3, 3)
            axes = self.data.geom_xmat[ids].reshape(-1, 3, 3)
            boxes = self.model.geom_aabb[ids]
            centers = (self.data.geom_xpos[ids] + (axes @ boxes[:, :3, None]).squeeze(-1)) @ rotation
            half = (np.abs(rotation.T @ axes) @ boxes[:, 3:, None]).squeeze(-1)
            low, high = (centers - half).min(axis=0), (centers + half).max(axis=0)
            return Obb((rotation @ ((low + high) / 2)).tolist(), self.data.xquat[root].tolist(), (high - low).tolist())

    def _render_now(self, camera, width, height, fmt="png"):
        return super()._render_now(OVERVIEW if camera == "overview" else camera, width, height, fmt)

    def _editable(self, entity_id):
        raise EditError("inventory uses a packaged MJCF with a fixed layout")

    def _rebuild(self, scene):
        raise EditError("inventory uses a packaged MJCF with a fixed layout")
