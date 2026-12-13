"""The EHSBench environment in Isaac Lab Arena, for code that wants SceneStates and images: one task's scene, the
bimanual rig, seeded episodes.

    env = EHSBenchEnv("open_tube", headless=True)     # starts Isaac Sim (once per process), builds the scene
    state = env.reset(seed=3)                          # the seed's layout, arms at rig.HOME_Q, settled
    result = env.step(action)                          # one 30 Hz control step; action: see ACTION below
    result.state, result.success, result.done          # tasks.SceneState (table frame), the task's success term
    env.images()                                       # {camera: RGB (480, 640, 3) uint8} for rig.CAMERAS

ACTION (14): the left arm's robot.JOINTS (joint1..joint6 in rad, then the gripper joint7 as one finger's travel in
m, 0 closed to 0.05 open), then the right arm's. Absolute joint targets, the order and units of a bimanual
B601-RS follower (LeRobot's bi_* robots, vr-leader-bench's leader arms); the gripper target slews at the motor's
top speed, as on the real arm. Cartesian control and IK belong to the harness (ehsbench.kinematics plans for it).

This is the same Arena environment that Arena's runners build from the task's YAML (arena/tasks/<task>.yaml,
``--env_spec``); its terms (arena/mdp.py) do the resets, the action and the success term, and this class only drives
it. The world frame is the table frame
of ehsbench.rig. PhysX runs at 240 Hz (TGS, the SDF thread's iteration counts, validated by vr-leader-bench's
tools/check_cap_thread_isaac.py) under 30 Hz control. Cameras render only when images are asked for. The Arena task
(arena/task.py) ends an episode on success (tasks.success) or at the task's time limit; after that, call reset
before stepping again.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .. import rig
from ..tasks import TASKS, BodyState, Layout, SceneState, TaskSpec, sample_layout
from .episode import (ACTION_SIZE, CONTROL_HZ, PHYSICS_DT, SETTLE_S, SETTLE_STEPS, SOLVER_POSITION_ITERATIONS,  # noqa: F401
                      arm_slice, home_action, scene_objects)


def _t(value):
    return value.torch if hasattr(value, "torch") else value


def _np(value) -> np.ndarray:
    return _t(value).detach().cpu().numpy()


@dataclass
class StepResult:
    state: SceneState
    success: bool
    """The task's success term held this step (the episode then ended)."""
    terminated: bool
    truncated: bool
    """The task's time limit ran out."""

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


def arena_environment(task_id: str, *, liquid: str | None = None, cameras: bool = False):
    """The Arena environment of the task's YAML (episode.task_yaml), as ``--env_spec`` builds it; ``liquid`` replaces
    what the vessel holds. Needs Isaac Sim running."""
    from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec
    from isaaclab_arena.environment_spec.arena_env_graph_yaml_loader import load_env_graph_spec_dict

    from .episode import task_yaml

    data = load_env_graph_spec_dict(task_yaml(task_id))
    if liquid is not None:
        for obj in data["objects"]:
            if obj["registry_name"] == "ehsbench_vessel":
                obj["params"]["liquid"] = liquid
        data["task"]["subtasks"][0]["params"]["liquid"] = liquid
    return ArenaEnvGraphSpec.model_validate(data).to_arena_env(enable_cameras=cameras)


class EHSBenchEnv:
    def __init__(self, task: str | TaskSpec, *, liquid: str | None = None, headless: bool = True,
                 cameras: bool = True, device: str = "cuda:0", app=None):
        """``liquid``: none, clear or colored, instead of the task's own. ``app``: a running Isaac Sim app to reuse."""
        self.spec = TASKS[task] if isinstance(task, str) else task
        self.liquid = liquid or self.spec.liquid
        self.cameras_on = cameras
        if app is None:
            from isaaclab.app import AppLauncher

            kit_args = []
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if visible.isdigit():   # render on the pinned GPU only
                kit_args = [f"--/renderer/activeGpu={visible}", "--/renderer/multiGpu/enabled=false"]
            app = AppLauncher(headless=headless, enable_cameras=cameras, device=device,
                              kit_args=" ".join(kit_args)).app
        self.app = app
        from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
        from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg

        from .. import robot
        from . import mdp
        from .robot_assets import load_task_spec

        self._mdp = mdp
        self.drives = load_task_spec(robot.DRIVES_TASK)
        arena = arena_environment(self.spec.id, liquid=liquid, cameras=cameras)
        override = arena.env_cfg_callback

        def lazy_rendering(env_cfg):   # cameras render only when images() asks (the YAML renders every step)
            env_cfg = override(env_cfg) if override is not None else env_cfg
            env_cfg.sim.render_interval = env_cfg.decimation * 100000
            return env_cfg

        arena.env_cfg_callback = lazy_rendering
        builder = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(num_envs=1, solve_relations=False, device=device))
        self.env = builder.make_registered()
        base = self.env.unwrapped
        self.scene = base.scene
        self.ctx = mdp.context(base, self.spec.id, self.liquid)
        self.origin = _np(self.scene.env_origins)[0]
        self.control_dt = float(base.step_dt)
        self.t = 0.0
        self.arms = {arm: self.scene[f"{arm}_arm"] for arm in rig.ARMS}
        self.ik = self.ctx.ik
        self.joint_ids = self.ctx.joint_ids
        self.home = home_action()
        self.targets = self.home.copy()

    @property
    def layout(self) -> Layout:
        return self.ctx.layout

    def reset(self, seed: int = 0, layout: Layout | None = None) -> SceneState:
        """Start episode ``seed``: its layout (tasks.sample_layout, or ``layout``), both arms at rig.HOME_Q with the grippers
        open, every object at rest."""
        import torch

        self.ctx.pending_layout = layout or sample_layout(self.spec, seed)
        with torch.inference_mode():
            self.env.reset()
        self.targets = self.home.copy()
        # The settle steps are control steps of the episode (Arena's progress tracker counts every one); the task's
        # time limit includes them (SETTLE_S). The action term holds the arms at home while they run.
        for _ in range(SETTLE_STEPS):
            self._step(self.targets)
        self.t = 0.0
        self.ctx.final_state = None
        return self.state()

    def _step(self, action: np.ndarray):
        import torch

        env = self.env.unwrapped
        env.sim.set_setting("/physics/fabricUpdateTransformations", False)
        with torch.inference_mode():
            return self.env.step(torch.tensor(action[None], dtype=torch.float32, device=env.device))

    def step(self, action) -> StepResult:
        """One control step toward the absolute joint targets ``action`` (ACTION, 14 values)."""
        action = np.asarray(action, float)
        assert action.shape == (ACTION_SIZE,), f"action must have {ACTION_SIZE} values, got {action.shape}"
        self.targets = action.copy()
        _, _, terminated, truncated, _ = self._step(action)
        self.t += self.control_dt
        terminated = bool(_np(terminated).reshape(-1)[0])
        truncated = bool(_np(truncated).reshape(-1)[0])
        won = False
        if terminated:
            manager = self.env.unwrapped.termination_manager
            won = "success" in manager.active_terms and bool(_np(manager.get_term("success")).reshape(-1)[0])
        # Arena resets a finished episode inside step: report the state it ended in.
        final = self.ctx.final_state
        state = final if (terminated or truncated) and final is not None else self.state()
        return StepResult(state, won, terminated, truncated)

    # --- state ----------------------------------------------------------------------------------------------------

    def body(self, name: str) -> BodyState:
        return self._mdp.body(self.env.unwrapped, name)

    def state(self) -> SceneState:
        """Where everything is now (table frame), the arms' measured joints and pinch points, the finger contacts."""
        return self._mdp.read_state(self.env.unwrapped, self.ctx)

    def images(self, cameras=rig.CAMERAS) -> dict[str, np.ndarray]:
        """Render now and return each camera's RGB image (480, 640, 3) uint8."""
        if not self.cameras_on:
            return {}
        env = self.env.unwrapped
        env.sim.set_setting("/physics/fabricUpdateTransformations", True)
        env.sim.render()
        env.sim.render()   # twice: the first picks up the new transforms, the second the materials (RTX warm-up)
        images = {}
        for name in cameras:
            camera = self.scene.sensors[f"{name}_camera"]
            camera.update(dt=0.0, force_recompute=True)
            images[name] = _np(camera.data.output["rgb"])[0, ..., :3]
        return images

    def close(self) -> None:
        self.env.close()
        self.app.close()
