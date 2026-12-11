"""The EHSBench task as an Isaac Lab Arena task: the scene's sensors, the success term and the time limit.

Like Arena's own tasks (LiftObjectTask, PickAndPlaceTask), success is a CompletionCriteria whose predicate is the
task's success term, ehsbench.tasks.success, evaluated on the simulator's state each control step; Arena turns it
into the ``success`` termination. The partial-credit ladders are the harness's (MrRobo), not the task's.
"""

from __future__ import annotations

from typing import Any, Callable

from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg


class EHSBenchTask(TaskBase):
    name = "ehsbench"

    def __init__(self, task_id: str, scene_cfg: Any, success: Callable[[Any], Any], episode_length_s: float,
                 description: str):
        """``success(env)``: a bool tensor (num_envs,), the task's success term on the current state."""
        super().__init__(episode_length_s=episode_length_s, task_description=description)
        self.task_id = task_id
        self._scene_cfg = scene_cfg
        self._success = success

    def get_scene_cfg(self) -> Any:
        return self._scene_cfg

    def get_termination_cfg(self) -> TaskTerminationCfg:
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[CompletionCriteria(name=self.task_id, predicate_sequence=[self._success])],
        )

    def get_events_cfg(self) -> Any:
        return None

    def get_mimic_env_cfg(self, arm_mode: Any) -> Any:
        return None

    def get_metrics(self) -> list:
        return []
