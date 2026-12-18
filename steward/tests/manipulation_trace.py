"""Failure evidence for the single-episode drawer and puzzle tests."""

from collections import deque
import json
from pathlib import Path

from steward.json_types import numpy_json


class ManipulationTrace:
    """Record World measurements independently of the observations used by Ego."""

    def __init__(self, host, runtime, monkeypatch):
        self.sim = sim = host.sim
        self.runtime = runtime
        self.scene = dict(scenario=host.scenario["name"], seed=host.seed, phase=host.phase,
                          bodies={key: body["id"] for key, body in host.embodiments.items()})
        self.objects = [entity.id for entity in sim.template.entities if entity.rigid.root.value == "free"]
        self.probes = []
        self.releases = []
        self.flip_piece = None
        self.samples = deque(maxlen=1200)
        self.next_sample = None
        self.pieces = {key: (sim._root_body(key), sim._free_joint_dof(key))
                       for key in self.objects if key.startswith("w:piece-")}
        attach = sim._try_attach

        def record_close(robot, grip, link):
            # Capture before the skill can retract or attempt a different probe.
            tcp = sim.grasp_point(robot.entity_id, link)
            job = runtime.executor.current
            belief = runtime._motion_belief or {}
            receipt = runtime.receipts.get(job.receipt, {}) if job else {}
            target = receipt.get("params", {}).get("target")
            positions = {key: sim._entity_pose(key)["p"] for key in self.objects}
            attach(robot, grip, link)
            self.probes.append(dict(t=sim.time, step=sim.step_count, job=job.id if job else None,
                                    target=target, targetEstimate=belief.get("entities", {}).get(target),
                                    observationTime=belief.get("stamp"), egoVersion=runtime.estimator.version,
                                    gripper=link, tcp=tcp,
                                    positionsM=positions, attached=grip.attached, event=sim.events[-1]))

            if grip.attached in self.pieces and receipt.get("params", {}).get("flip"):
                self.flip_piece = grip.attached

        release = sim._release

        def record_release(robot, grip):
            if grip.attached and grip.attached == self.flip_piece:
                self.releases.append(dict(t=sim.time, piece=grip.attached, pose=sim._entity_pose(grip.attached)))
            release(robot, grip)

        monkeypatch.setattr(sim, "_try_attach", record_close)
        monkeypatch.setattr(sim, "_release", record_release)

    def sample(self):
        """Keep the latest minute at 20 Hz from the start of pouring or a flip grasp."""
        sim = self.sim
        job = self.runtime.executor.current
        if self.next_sample is None:
            if not self.flip_piece and (not job or job.skill != "pour"):
                return
        elif sim.time < self.next_sample:
            return
        self.next_sample = sim.time + 0.05
        pieces = {key: dict(positionM=sim.data.xpos[body].tolist(),
                            velocityMps=sim.data.qvel[dof:dof + 3].tolist())
                  for key, (body, dof) in self.pieces.items() if not self.flip_piece or key == self.flip_piece}
        if self.flip_piece:
            body, _ = self.pieces[self.flip_piece]
            pieces[self.flip_piece]["quaternionWXYZ"] = sim.data.xquat[body].tolist()
        self.samples.append(dict(t=sim.time, job=job.id if job else None, pieces=pieces))

    def save(self, directory: Path, report):
        """Write only the failed case, including rejected predictions without a job."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (report.nodeid.split("::")[-1] + ".json")
        data = dict(test=report.nodeid, failure=report.longreprtext, **self.scene,
                    receipts=list(self.runtime.receipts.values()),
                    jobs=[job.to_dict() for job in self.runtime.executor.jobs.values()],
                    probes=self.probes, releases=self.releases, trajectory=list(self.samples))
        path.write_text(json.dumps(data, default=numpy_json, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"Manipulation diagnostics: {path}")
