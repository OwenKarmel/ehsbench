"""What an EHSBench episode is, independent of the simulator: its timing, its layout seed, the objects of its scene
and where they start, and the context the Arena terms (arena/mdp.py) share.

Pure numpy: imports and tests without Isaac Sim.

Timing: PhysX runs at 240 Hz under 30 Hz control. Each episode starts with SETTLE_S of settling, in which the arms
hold rig.HOME_Q whatever the policy sends (the action term does this), so that objects come to rest before the
policy acts. The settling steps count as control steps of the episode, and the task's time limit includes them.

Seeds: episode ``k`` of a run started with ``--seed s`` has the layout ``tasks.sample_layout(task, s + k)``. A one-episode
run with ``--seed s`` therefore has the same layout as ``EHSBenchEnv.reset(seed=s)``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import rig, robot
from ..tasks import PROPS, Layout, SceneState, TaskSpec

PHYSICS_DT = 1.0 / float(os.environ.get("EHSBENCH_PHYSICS_HZ", "240"))
SOLVER_POSITION_ITERATIONS = int(os.environ.get("EHSBENCH_SCENE_SOLVER_ITERS", "192"))
CONTROL_HZ = rig.CONTROL_HZ
SETTLE_S = 0.5
SETTLE_STEPS = round(SETTLE_S * CONTROL_HZ)
ACTION_SIZE = 2 * len(robot.JOINTS)
DECIMATION = round(1.0 / (CONTROL_HZ * PHYSICS_DT))


TASK_YAMLS = Path(__file__).resolve().parent / "tasks"
"""The tasks' Arena environment YAMLs (``--env_spec``), one per ehsbench.tasks.TASKS id."""


def task_yaml(task_id: str) -> Path:
    """The Arena environment YAML of task ``task_id``."""
    path = TASK_YAMLS / f"{task_id}.yaml"
    assert path.is_file(), f"No environment YAML for task {task_id!r} in {TASK_YAMLS}"
    return path


def layout_seed(run_seed: int | None, episode_index: int) -> int:
    """The layout seed of episode ``episode_index`` (0, 1, ...) of a run started with ``run_seed``."""
    return int(run_seed or 0) + int(episode_index)


def scene_objects(spec: TaskSpec) -> dict[str, str]:
    """Scene name -> the USD key (assets.scene_usds) of every rigid object the task has."""
    objects = {"vessel": "vessel", "cap": "cap", "beaker": "beaker"}
    if spec.vessel == "tube_50ml":
        if spec.capability == "pick_place":
            objects.update(source_rack="rack", destination_rack="rack")
        else:
            objects["rack"] = "rack"
    elif spec.capability == "pick_place":
        objects.update(source_square="tape_square", destination_square="tape_square")
    return objects


def layout_poses(spec: TaskSpec, layout: Layout) -> dict[str, tuple[tuple, tuple]]:
    """Start poses (position, quaternion x y z w), table frame, of every rigid object for ``layout``."""
    from scipy.spatial.transform import Rotation

    from .. import geometry as geo

    def yaw_quat(yaw):
        return tuple(float(v) for v in Rotation.from_euler("z", yaw).as_quat())

    g = geo.VESSELS[spec.vessel]
    start = np.asarray(layout.vessel_pos, float)
    poses = {"vessel": (tuple(start), yaw_quat(layout.vessel_yaw)),
             # seated: the cap mesh is phased for zero relative yaw
             "cap": (tuple(start + (0.0, 0.0, g.seated_cap_z)), yaw_quat(layout.vessel_yaw)),
             "beaker": ((*PROPS["beaker"], 0.0), yaw_quat(0.0))}
    for name, rack in layout.racks.items():
        key = "rack" if name == "rack" else f"{name}_rack"
        poses[key] = ((rack.x, rack.y, 0.0), yaw_quat(rack.yaw))
    for name, square in layout.squares.items():
        poses[f"{name}_square"] = ((square.x, square.y, 0.0), yaw_quat(square.yaw))
    return {k: (tuple(map(float, p)), q) for k, (p, q) in poses.items()}


def home_action() -> np.ndarray:
    """Both arms at rig.HOME_Q with the grippers open: where every episode starts."""
    return np.concatenate([np.append(rig.HOME_Q[arm], robot.GRIPPER_OPEN) for arm in rig.ARMS])


def arm_slice(arm: str) -> slice:
    i = rig.ARMS.index(arm)
    return slice(7 * i, 7 * i + 7)


@dataclass
class EpisodeContext:
    """The current episode of one EHSBench environment: the state its Arena terms (arena/mdp.py) share."""

    spec: TaskSpec
    liquid: str
    layout: Layout
    ik: dict[str, Any]
    """rig.arm_ik per arm."""
    episode: int = 0
    """How many episodes have started (the reset event counts them)."""
    pending_layout: Layout | None = None
    """The layout the next reset uses instead of the seeded one (EHSBenchEnv.reset sets it)."""
    final_state: SceneState | None = None
    """The state the success predicate last saw: an episode's final state, once Arena has reset it."""
    joint_ids: dict[str, list[int]] = field(default_factory=dict)
    """Per arm, the articulation's indices of robot.JOINTS then the mimic fingers."""

    @property
    def objects(self) -> dict[str, str]:
        return scene_objects(self.spec)

    @property
    def home(self) -> np.ndarray:
        return home_action()
