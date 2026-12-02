"""The packaged inventory MJCF running on the Steward world clock."""

from xml.etree import ElementTree

import mujoco
import numpy as np

from steward.inventory import OVERVIEW, SCENE_PATH
from steward.math3d import pose_compose, pose_inverse
from steward.scene.extent import Obb
from steward.scene.mjcf import EntityNames, MjcfBuild
from steward.scene.schema import Entity, Joint, Link, RigidTree, SceneState, exact, pose
from steward.world.sim import EditError, WorldSim


class InventoryWorld(WorldSim):
    """Simulate the imported model and expose its bodies to the console and World State."""

    def __init__(self, **options):
        # This world has no Ego Runtime to request clock steps while the operator watches.
        super().__init__({}, **(options | {"freeze_idle": False}))

    def _compile_scene(self, scene_dict: dict) -> dict[tuple[str, str, str], str]:
        xml = ElementTree.Element("mujoco")
        ElementTree.SubElement(xml, "include", file=str(SCENE_PATH))
        self.build = MjcfBuild(ElementTree.tostring(xml, encoding="unicode"), {}, {})
        self.model = self.build.compile()
        self.timestep = self.model.opt.timestep
        self.template = SceneState(mode="world")
        self._geom_ids = {}
        self.paused = True

        robot_bodies = []
        for i in range(1, self.model.nbody):
            body = self.model.body(i)
            if body.name.startswith("/World/Inventory/"):
                location = body.name.removeprefix("/World/Inventory/")
                self._add_entity(f"w:{location}", "object", "inventory-item", [i])
            elif body.name == "/World/Robot" or body.name.startswith("/World/Robot/"):
                robot_bodies.append(i)
        self._add_entity("w:inventory-robot", "robot", "dual-piper", robot_bodies)
        return {}

    def _add_entity(self, eid: str, role: str, category: str, bodies: list[int]) -> None:
        model = self.model
        root = model.body(bodies[0])
        names = EntityNames()
        tree = RigidTree(exact("free" if role == "object" else "fixed"), [])
        for i in bodies:
            body = model.body(i)
            names.bodies[body.name] = body.name
            tree.links.append(Link(body.name, body.name.rsplit("/", 1)[-1]))
            if i == root.id:
                continue
            parent_id = model.body_parentid[i]
            parent = model.body(parent_id).name if parent_id else root.name
            origin = pose(body.pos, body.quat)
            if not parent_id:
                origin = pose_compose(pose_inverse(pose(root.pos, root.quat)), origin)
            jid = model.body_jntadr[i]
            kind, key, axis = "fixed", body.name, None
            if jid >= 0:
                joint = model.joint(jid)
                kind = "prismatic" if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_SLIDE else "revolute"
                key, axis = joint.name, exact(joint.axis.tolist())
                names.joints[key] = key
            tree.joints.append(Joint(key, parent, body.name, exact(kind), exact(origin),
                                     exact([0.0]), exact([0.0]), axis=axis))
        self.template.entities.append(Entity(eid, role, exact(category), exact(pose(root.pos, root.quat)), tree))
        self.build.names[eid] = names
        self._geom_ids[eid] = np.flatnonzero(np.isin(model.geom_bodyid, bodies))

    def entity_obb(self, entity_id: str, links: list[str] | None = None) -> Obb:
        """Bounds of the native mesh and primitive geoms in the entity root frame."""
        with self.lock:
            ids = self._geom_ids[entity_id]
            if links is not None:
                bodies = [self.model.body(name).id for name in links]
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
