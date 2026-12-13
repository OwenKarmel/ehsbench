"""The Isaac Lab terms of an EHSBench environment: the arms' action, the per-episode reset, the scene state, the
success predicate and the per-episode record.

These are what make an EHSBench task a self-contained Arena environment: Arena's policy_runner (or any Arena runner)
resets it, steps it and scores it with no EHSBench code around the environment. EHSBenchEnv (arena/env.py) wraps the
same environment for code that wants SceneStates and images.

Import only after Isaac Sim has started. Every term finds the episode's EpisodeContext (arena/episode.py) on the
environment, ``env._ehsbench``, creating it on first use from its ``task_id`` and ``liquid`` parameters.
One environment per process (num_envs 1), as EHSBenchEnv has always run.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import numpy as np
import torch
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

from .. import rig, robot
from ..tasks import TASKS, ArmState, BodyState, SceneState, sample_layout, success
from .episode import SETTLE_S, SETTLE_STEPS, EpisodeContext, layout_poses, layout_seed

DRIVEN = tuple(robot.JOINTS) + tuple(name for name, _ in robot.GRIPPER_MIMIC)
"""The joints each arm's action term drives, in order: robot.JOINTS, then the mimic fingers."""


def _t(value):
    return value.torch if hasattr(value, "torch") else value


def _np(value) -> np.ndarray:
    return _t(value).detach().cpu().numpy()


# --- the episode context ----------------------------------------------------------------------------------------


def context(env, task_id: str | None = None, liquid: str | None = None) -> EpisodeContext:
    """The environment's EpisodeContext, created on first use (then ``task_id`` is needed)."""
    ctx = getattr(env, "_ehsbench", None)
    if ctx is None:
        assert task_id is not None, "This environment has no EHSBench episode yet: reset it first."
        assert env.num_envs == 1, f"EHSBench runs one environment per process, not {env.num_envs}"
        spec = TASKS[task_id]
        ctx = EpisodeContext(spec=spec, liquid=liquid or spec.liquid, layout=sample_layout(spec, 0),
                             ik={arm: rig.arm_ik(arm) for arm in rig.ARMS})
        for arm in rig.ARMS:
            ids = env.scene[f"{arm}_arm"].find_joints(list(DRIVEN), preserve_order=True)[0]
            ctx.joint_ids[arm] = [int(i) for i in _t(ids)]
        env._ehsbench = ctx
    return ctx


# --- action -----------------------------------------------------------------------------------------------------


class B601RSArmAction(JointPositionAction):
    """One arm's absolute joint targets (7): joint1..joint6 in rad, then the gripper as one finger's travel in m
    (0 closed to 0.05 open), the order and units of a B601-RS follower.

    The gripper target slews at the motor's top speed, as on the real arm, and the mimic fingers copy it. In the
    episode's first SETTLE_STEPS control steps the arm holds rig.HOME_Q, grippers open, whatever the action is.
    """

    cfg: B601RSArmActionCfg

    def __init__(self, cfg: B601RSArmActionCfg, env):
        super().__init__(cfg, env)
        n = self.num_envs
        self._home = torch.tensor([*rig.HOME_Q[cfg.arm], robot.GRIPPER_OPEN], dtype=torch.float32, device=self.device)
        self._mimic = torch.tensor([f for _, f in robot.GRIPPER_MIMIC], dtype=torch.float32, device=self.device)
        self._processed_actions = torch.zeros(n, len(DRIVEN), device=self.device)
        self._gripper = torch.full((n,), robot.GRIPPER_OPEN, device=self.device)
        self.commanded = self._home.repeat(n, 1)
        """The targets in effect (n, 7): the action, or HOME_Q while settling."""

    @property
    def action_dim(self) -> int:
        return len(robot.JOINTS)

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        settling = (self._env.episode_length_buf < self.cfg.settle_steps).unsqueeze(-1)
        self.commanded = torch.where(settling, self._home.expand_as(actions), actions)
        limit = self.cfg.gripper_speed * self._env.step_dt
        step = torch.clamp(self.commanded[:, 6] - self._gripper, -limit, limit)
        self._gripper = self._gripper + step
        grip = self._gripper.unsqueeze(-1)
        self._processed_actions = torch.cat([self.commanded[:, :6], grip, grip * self._mimic], dim=-1)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        # Not in place: these may be inference tensors, and an explicit reset runs outside inference mode.
        resetting = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        resetting[slice(None) if env_ids is None else env_ids] = True
        self._raw_actions[resetting] = self._home
        self.commanded = torch.where(resetting.unsqueeze(-1), self._home, self.commanded)
        self._gripper = torch.where(resetting, torch.full_like(self._gripper, robot.GRIPPER_OPEN), self._gripper)


@configclass
class B601RSArmActionCfg(JointPositionActionCfg):
    class_type: type = B601RSArmAction
    arm: str = MISSING
    """left or right: whose HOME_Q the arm holds while settling."""
    gripper_speed: float = MISSING
    """The gripper motor's top speed (m/s of finger travel)."""
    settle_steps: int = SETTLE_STEPS
    joint_names: list[str] = list(DRIVEN)
    use_default_offset: bool = False
    preserve_order: bool = True


# --- reset ------------------------------------------------------------------------------------------------------


def _write_pose(env, name: str, pos, quat_xyzw) -> None:
    asset = env.scene[name]
    origin = _t(env.scene.env_origins)[0]
    pose = torch.tensor([[*pos, *quat_xyzw]], dtype=torch.float32, device=env.device)
    pose[0, :3] += origin
    ids = torch.tensor([0], device=env.device)
    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.device), env_ids=ids)


def write_arm_joints(env, ctx: EpisodeContext, targets: np.ndarray) -> None:
    """Put both arms at the joint targets ``targets`` (ACTION order, 14), at rest, and drive them there."""
    ids = torch.tensor([0], device=env.device)
    for i, arm in enumerate(rig.ARMS):
        q = list(targets[7 * i:7 * i + 7])
        values = torch.tensor([q + [q[-1] * f for _, f in robot.GRIPPER_MIMIC]], dtype=torch.float32, device=env.device)
        art = env.scene[f"{arm}_arm"]
        joint_ids = ctx.joint_ids[arm]
        art.write_joint_position_to_sim_index(position=values, joint_ids=joint_ids, env_ids=ids)
        art.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(values), joint_ids=joint_ids, env_ids=ids)
        art.set_joint_position_target_index(target=values, joint_ids=joint_ids, env_ids=ids)


def reset_episode(env, env_ids: torch.Tensor, task_id: str, liquid: str) -> None:
    """Reset event: start the next episode at its seeded layout (episode.layout_seed), or at the layout
    EHSBenchEnv.reset asked for, with both arms at rig.HOME_Q, grippers open, and every object at rest."""
    ctx = context(env, task_id, liquid)
    if ctx.pending_layout is not None:
        layout, ctx.pending_layout = ctx.pending_layout, None
    else:
        layout = sample_layout(ctx.spec, layout_seed(env.cfg.seed, env.get_episode_index(0)))
    ctx.layout = layout
    ctx.episode += 1
    ctx.final_state = None
    write_arm_joints(env, ctx, ctx.home)
    for name, (pos, quat) in layout_poses(ctx.spec, layout).items():
        _write_pose(env, name, pos, quat)


# --- state --------------------------------------------------------------------------------------------------------


def body(env, name: str, env_id: int = 0) -> BodyState:
    data = env.scene[name].data
    origin = _np(env.scene.env_origins)[env_id]
    return BodyState(_np(data.root_pos_w)[env_id] - origin, _np(data.root_quat_w)[env_id],
                     _np(data.root_lin_vel_w)[env_id])


def finger_contacts(env, arm: str, env_id: int = 0) -> dict[str, tuple[float, float]]:
    """Per object (vessel, cap), the largest contact force on each finger (N)."""
    forces = []
    for jaw in ("fixed", "moving"):
        matrix = _t(env.scene[f"{arm}_contact_{jaw}"].data.force_matrix_w)[env_id]   # (bodies, filters, 3)
        forces.append(matrix.norm(dim=-1).max(dim=0).values.cpu().numpy())
    return {name: (float(forces[0][k]), float(forces[1][k])) for k, name in enumerate(("vessel", "cap"))}


def read_state(env, ctx: EpisodeContext | None = None, env_id: int = 0) -> SceneState:
    """Where everything is now (table frame), the arms' measured joints, pinch points and commanded grippers, the
    finger contacts. ``t`` counts from the end of settling (negative while settling)."""
    ctx = ctx or context(env)
    arms = {}
    for arm in rig.ARMS:
        q = _np(env.scene[f"{arm}_arm"].data.joint_pos)[env_id, ctx.joint_ids[arm][:7]]
        pos, rot = ctx.ik[arm].fk(q[:6])
        target = float(_np(env.action_manager.get_term(f"{arm}_arm_joints").commanded)[env_id, 6])
        arms[arm] = ArmState(q=q[:6], gripper=float(q[6]), gripper_target=target, pinch_pos=pos, pinch_rot=rot,
                             contacts=finger_contacts(env, arm, env_id))
    objects = {name: body(env, name, env_id) for name in ctx.objects}
    t = float(_np(env.episode_length_buf)[env_id]) * env.step_dt - SETTLE_S
    return SceneState(t, arms, objects)


# --- success and the episode record -----------------------------------------------------------------------------


class SuccessPredicate:
    """The task's success term (tasks.success) on the current state, for Arena's CompletionCriteria.

    It keeps the state it judged on the context (``final_state``): when an episode ends, Arena resets it inside
    the same step, and that is how EHSBenchEnv still reports the state the episode ended in.
    """

    def __init__(self, task_id: str, liquid: str):
        self.task_id, self.liquid = task_id, liquid
        self.__name__ = f"ehsbench_{task_id}_success"

    def __call__(self, env) -> torch.Tensor:
        ctx = context(env, self.task_id, self.liquid)
        state = read_state(env, ctx)
        ctx.final_state = state
        return torch.tensor([success(state, ctx.layout, ctx.spec)], dtype=torch.bool, device=env.device)


def record_episode(env, env_id: int, task_id: str, liquid: str) -> dict:
    """Episode recorder term (Arena files it under the term's name, ``ehsbench``): the episode's task, layout seed
    and layout, and where its objects ended up."""
    ctx = context(env, task_id, liquid)
    state = read_state(env, ctx, env_id)
    return {
        "task": ctx.spec.id, "liquid": ctx.liquid, "layout_seed": int(ctx.layout.seed), "layout": ctx.layout.to_json(),
        "success_term": bool(success(state, ctx.layout, ctx.spec)), "sim_s": round(state.t, 3),
        "objects": {name: {"pos": [round(float(v), 4) for v in b.pos], "tilt_deg": round(b.tilt_deg(), 2)}
                    for name, b in state.objects.items()},
    }
