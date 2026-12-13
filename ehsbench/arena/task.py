"""The EHSBench task as a registered Isaac Lab Arena task, ``kind: EHSBenchTask`` in an environment YAML.

    task:
      composition: atomic
      description: Lift the 50 mL tube out of the green rack, at least 15 cm up.
      subtasks:
      - kind: EHSBenchTask
        params: {task_id: lift_tube, vessel: vessel, cap: cap}

``task_id`` is one of ehsbench.tasks.TASKS; ``vessel`` and ``cap`` are the ids of the scene's vessel and cap. Like
Arena's own tasks (LiftObjectTask, PickAndPlaceTask), success is a CompletionCriteria whose predicate is the task's
success term, ehsbench.tasks.success, evaluated on the simulator's state each control step; Arena turns it into the
``success`` termination. The task's reset event (mdp.reset_episode) lays out each episode from its seed, its contact
sensors measure the fingers' forces on the vessel and cap, and its episode recorder term writes the layout. The
partial-credit ladders are the harness's (MrRobo), not the task's.
"""

from __future__ import annotations

from typing import Any

from isaaclab.envs.common import ViewerCfg

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.assets.register import register_task
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg

from .. import rig
from ..tasks import TASKS
from .episode import SETTLE_S


@register_task
class EHSBenchTask(TaskBase):
    def __init__(self, task_id: str, vessel: Asset, cap: Asset, liquid: str | None = None,
                 episode_length_s: float | None = None, task_description: str | None = None):
        """``liquid``: what the vessel holds, if not the task's own (it must match the vessel asset's)."""
        assert task_id in TASKS, f"Unknown EHSBench task {task_id!r}; one of {sorted(TASKS)}"
        spec = TASKS[task_id]
        assert (vessel.name, cap.name) == ("vessel", "cap"), (
            f"The vessel and cap must have the ids vessel and cap, not {vessel.name} and {cap.name}")
        super().__init__(episode_length_s=episode_length_s or spec.episode_length_s + SETTLE_S,
                         task_description=task_description or spec.instruction)
        self.task_id = task_id
        self.liquid = liquid or spec.liquid

    def get_scene_cfg(self) -> Any:
        """The fingers' contact sensors, filtered to the vessel and the cap."""
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.utils import configclass

        from .embodiment import jaw_and_wrist_prims, rig_usd_and_drives

        prims = jaw_and_wrist_prims(*rig_usd_and_drives())
        filters = ["{ENV_REGEX_NS}/vessel", "{ENV_REGEX_NS}/cap"]
        sensors = {f"{arm}_contact_{jaw}": ContactSensorCfg(prim_path=prims[arm][jaw], filter_prim_paths_expr=filters)
                   for arm in rig.ARMS for jaw in ("fixed", "moving")}
        cls = configclass(type("EHSBenchContactSensorsCfg", (), {
            "__annotations__": {name: ContactSensorCfg for name in sensors}, **sensors}))
        return cls()

    def get_termination_cfg(self) -> TaskTerminationCfg:
        from . import mdp

        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[CompletionCriteria(name=self.task_id,
                                        predicate_sequence=[mdp.SuccessPredicate(self.task_id, self.liquid)])],
        )

    def get_events_cfg(self) -> Any:
        from isaaclab.managers import EventTermCfg
        from isaaclab.utils import configclass

        from . import mdp

        @configclass
        class EHSBenchEventsCfg:
            reset_ehsbench_episode = EventTermCfg(func=mdp.reset_episode, mode="reset",
                                                  params={"task_id": self.task_id, "liquid": self.liquid})

        return EHSBenchEventsCfg()

    def get_episode_recorder_terms(self) -> dict:
        from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg

        from . import mdp

        return {"ehsbench": EpisodeRecorderTermCfg(func=mdp.record_episode,
                                                   params={"task_id": self.task_id, "liquid": self.liquid})}

    def get_mimic_env_cfg(self, arm_mode: Any) -> Any:
        return None

    def get_metrics(self) -> list:
        return []

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(eye=(-0.75, -0.85, 0.75), lookat=(0.30, 0.0, 0.05))
