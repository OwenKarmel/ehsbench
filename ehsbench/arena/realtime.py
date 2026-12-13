"""Opt-in, headless single-environment acceleration for the EHSBench Isaac Sim build."""

from __future__ import annotations

import ctypes
import hashlib
import os
from functools import partial
from pathlib import Path
from typing import NamedTuple

# The launch arguments and device structures are private to this exact plugin.
PHYSX_GPU_SHA256 = "df06853fa8ddeaca0070f9a350439818ed5a949ad1c446eb4cddc1dd09739867"


class Counts(NamedTuple):
    mesh: int
    fused: int
    stock: int
    last_fallback: int


def _check_plugin() -> None:
    paths = set()
    for mapping in Path("/proc/self/maps").read_text().splitlines():
        parts = mapping.split(maxsplit=5)
        if len(parts) == 6 and "libPhysXGpu_64.so" in parts[5]:
            paths.add(Path(parts[5]))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one loaded Isaac Sim GPU PhysX plugin, found {paths}")
    plugin = paths.pop()
    with plugin.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != PHYSX_GPU_SHA256:
        raise RuntimeError(f"Unsupported GPU PhysX plugin {plugin} ({digest})")


class Realtime:
    """Headless EHSBench control. Arena manages resets, settling and episode boundaries."""

    def __init__(self, env, directory: str):
        import torch
        import warp as wp

        base = env.env.unwrapped
        physics = base.cfg.sim.physics
        if (env.cameras_on or base.num_envs != 1 or base.cfg.decimation != 8 or base.physics_dt != 1 / 240
                or physics.solver_type != 1 or physics.max_position_iteration_count != 192
                or physics.max_velocity_iteration_count != 1 or physics.gpu_max_num_partitions != 1
                or base._physics_handles_decimation
                or not str(base.device).startswith("cuda") or torch.cuda.get_device_capability(base.device) != (12, 0)):
            raise RuntimeError("Real-time mode requires one headless EHSBench scene, cameras off, "
                               "240 Hz, 192 TGS iterations and an sm_120 GPU")
        _check_plugin()
        self._api = ctypes.CDLL(None)
        self._api.ehsEnable.argtypes = [ctypes.c_char_p]
        self._api.ehsEnable.restype = None
        self._api.ehsStats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self._api.ehsStats.restype = None
        self._state = StateReader(env)
        self._env = env
        self._assets = [*env.arms.values(), *(env.scene[k] for k in self._state.objects)]
        self._no = torch.zeros(1, dtype=torch.bool)
        # The fast control loop only implements the public EHSBench step.
        # Preserve Gym bookkeeping when other managers are installed.
        self._stream = (base.termination_manager.active_terms == ["time_out", "success"]
                        and base.recorder_manager.active_terms == ["progress_tracking"]
                        and not base.reward_manager.active_terms
                        and set(base.event_manager.active_terms) <= {"reset"})
        # BimanualActionsCfg uses the nine native joints in order, unit
        # scale, no offset and only implicit position actuators. EHSBenchEnv
        # already includes both mimic joints and applies the gripper slew.
        self._ids = wp.array([0], dtype=wp.int32, device=base.device)
        self._targets = []
        for name, arm in env.arms.items():
            if env.joint_ids[name] != list(range(9)):
                raise RuntimeError("Real-time mode needs the original B601-RS joint order")
            target = arm.data.joint_pos_target.torch
            self._targets.append((arm.root_view, target, wp.from_torch(target)))
        self._api.ehsEnable(os.fsencode(directory))

    def read(self, env):
        return self._state.read(env)

    def snapshot(self):
        """Additional physical state from the same read as the last control tick."""
        reader = self._state
        data = reader.last
        fields = {}
        for i, name in enumerate(reader.arms):
            fields[f"{name}.q"] = data[9 * i:9 * i + 9].copy()
            fields[f"{name}.dq"] = data[18 + 9 * i:27 + 9 * i].copy()
        for i, name in enumerate(reader.objects):
            j = 36 + 13 * i
            fields[f"{name}.omega"] = data[j + 10:j + 13].copy()
        return fields

    def counts(self) -> Counts:
        values = (ctypes.c_uint64 * 4)()
        self._api.ehsStats(values)
        return Counts(*values)

    def close(self):
        self._api.ehsEnable(None)

    def _write(self, action):
        for i, (view, target, buffer) in enumerate(self._targets):
            target.copy_(action[:, 9 * i:9 * (i + 1)])
            view.set_dof_position_targets(buffer, self._ids)

    def control_step(self, action):
        """Run a live command and evaluate the same two EHSBench termination conditions."""
        owner = self._env
        gym = owner.env
        if not self._stream:
            return self.step(gym, action)
        base = gym.unwrapped
        self._write(action)
        for _ in range(base.cfg.decimation):
            base.sim.step(render=False)
        # Arena advances the success predicate exactly once per tick. The
        # predicate reads the live PhysX tensors and caches the public state.
        base.common_step_counter += 1
        base.episode_length_buf += 1
        base.update_task_progress()
        if bool(base.progress_tracker.is_complete()[0]) or int(base.episode_length_buf[0]) >= base.max_episode_length:
            # Hand this same tick to the managed episode boundary. Gym adds
            # these counters itself. Arena deduplicates update_task_progress
            # by common_step_counter and performs its usual autoreset.
            base.common_step_counter -= 1
            base.episode_length_buf -= 1
            return self.step(gym, action, advanced=True)

        # No rewards or interval events are installed. The EHSBench control
        # API needs neither Gym's training observations nor the recorder.
        for asset in self._assets:
            asset.update(owner.control_dt)
        base._sim_step_counter += base.cfg.decimation
        return None, None, self._no, self._no, None

    def step(self, env, action, *, advanced=False):
        # Arena has a physics-owned decimation path. The two arms use implicit
        # actuators with constant position targets throughout the control tick.
        # Write those once, then do *all* eight simulate/fetch cycles. The lazy
        # contact sensors have no history and are read only at the control rate.
        base = env.unwrapped
        sim = base.sim
        step = sim.step
        decimation = base.cfg.decimation
        overrides = []

        def override(obj, name, replacement):
            overrides.append((obj, name, vars(obj).get(name)))
            setattr(obj, name, replacement)

        def restore():
            while overrides:
                obj, name, previous = overrides.pop()
                if previous is None:
                    delattr(obj, name)
                else:
                    setattr(obj, name, previous)

        def advance(render=False):
            # Restore before any reset or recorder callback can use these
            # methods. Arena still processes actions and advances all managers.
            restore()
            if not advanced:
                for _ in range(decimation):
                    step(render=False)

        try:
            override(base, "_physics_handles_decimation", True)
            override(base.action_manager, "apply_action", lambda: None if advanced else self._write(action))
            override(base.scene, "write_data_to_sim", lambda: None)
            override(sim, "step", advance)
            return env.step(action)
        finally:
            restore()


class StateReader:
    """Read the same PhysX tensors as the Lab assets, with one host transfer per tick."""

    def __init__(self, env):
        self.objects = list(env._objects())
        self.arms = list(env.arms)
        self.sources = [env.arms[arm].root_view.get_dof_positions for arm in self.arms]
        self.sources.extend(env.arms[arm].root_view.get_dof_velocities for arm in self.arms)
        self.last = None
        for name in self.objects:
            view = env.scene[name].root_view
            self.sources.extend((view.get_transforms, view.get_velocities))
        for arm in self.arms:
            for jaw in ("fixed", "moving"):
                view = env.scene[f"{arm}_contact_{jaw}"].contact_view
                # The Lab sensor reports total contact force, including tangential forces.
                self.sources.extend((partial(view.get_normal_contact_force_matrix, dt=1 / 240),
                                     partial(view.get_friction_contact_force_matrix, dt=1 / 240)))
        self.buffers = [(None, None)] * len(self.sources)

    def read(self, env):
        import torch
        import warp as wp

        from ..tasks import ArmState, BodyState, SceneState

        values = []
        for i, source in enumerate(self.sources):
            raw = source()
            ptr, value = self.buffers[i]
            if ptr != raw.ptr:
                value = wp.to_torch(raw).reshape(-1)
                self.buffers[i] = (raw.ptr, value)
            values.append(value)
        # Four jaws, normal and friction, bodies, vessel and cap, xyz.
        matrix = torch.cat(values[-8:]).view(4, 2, -1, 2, 3)
        forces = (matrix[:, 0] + matrix[:, 1]).norm(dim=-1).max(dim=1).values
        data = torch.cat(values[:-8] + [forces.flatten()]).cpu().numpy()
        self.last = data
        measured = data[-8:].reshape(2, 2, 2)
        arms = {}
        for i, name in enumerate(self.arms):
            joints = data[9 * i:9 * i + 9][env.joint_ids[name][:7]]
            pos, rot = env.ik[name].fk(joints[:6])
            contacts = {obj: (float(measured[i, 0, k]), float(measured[i, 1, k]))
                        for k, obj in enumerate(("vessel", "cap"))}
            arms[name] = ArmState(joints[:6], float(joints[6]), float(env.targets[7 * i + 6]), pos, rot, contacts)
        objects = {}
        for i, name in enumerate(self.objects):
            j = 36 + 13 * i
            objects[name] = BodyState(data[j:j + 3] - env.origin, data[j + 3:j + 7], data[j + 7:j + 10])
        return SceneState(env.t, arms, objects)
