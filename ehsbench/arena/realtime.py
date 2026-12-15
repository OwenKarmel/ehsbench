"""Adapt the EHSBench control API to the shared physics accelerator."""

from __future__ import annotations

from functools import partial

from .accelerator import Accelerator


class Realtime(Accelerator):
    """Headless EHSBench control. Arena manages resets, settling and episode boundaries."""

    def __init__(self, env, directory: str):
        import torch
        import warp as wp

        base = env.env.unwrapped
        if base.num_envs != 1 or base._physics_handles_decimation:
            raise RuntimeError("The control adapter requires one environment with Lab decimation")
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
        offset = 0
        for name, arm in env.arms.items():
            target = arm.data.joint_pos_target.torch
            end = offset + target.shape[1]
            if env.joint_ids[name] != list(range(target.shape[1])):
                raise RuntimeError("Position targets must be in native joint order")
            self._targets.append((arm.root_view, target, wp.from_torch(target), slice(offset, end)))
            offset = end
        super().__init__(base.device, directory)

    def read(self, env):
        return self._state.read(env)

    def enable_stage_poses(self):
        """Include spectator link poses in the control tick's single host transfer."""
        self._state.enable_stage_poses(self._env)

    def stage_poses(self):
        return self._state.stage_poses()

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

    def _write(self, action):
        for view, target, buffer, joints in self._targets:
            target.copy_(action[:, joints])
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
        self.link_names = []
        for name in self.objects:
            view = env.scene[name].root_view
            self.sources.extend((view.get_transforms, view.get_velocities))
        for arm in self.arms:
            for jaw in ("fixed", "moving"):
                view = env.scene[f"{arm}_contact_{jaw}"].contact_view
                # The Lab sensor reports total contact force, including tangential forces.
                self.sources.extend((partial(view.get_normal_contact_force_matrix, dt=env.env.unwrapped.physics_dt),
                                     partial(view.get_friction_contact_force_matrix, dt=env.env.unwrapped.physics_dt)))
        self.buffers = [(None, None)] * len(self.sources)

    def enable_stage_poses(self, env):
        if self.link_names:
            return
        # The public EHSBench state already contains the rigid object rows.
        # Insert the optional link transforms just before the eight force
        # sources. This also captures the last visible state before autoreset.
        sources = []
        for name, art in env.scene.articulations.items():
            self.link_names.extend(f"{name}/{link}" for link in art.body_names)
            sources.append(art.root_view.get_link_transforms)
        self.sources[-8:-8] = sources
        self.buffers[-8:-8] = [(None, None)] * len(sources)

    def stage_poses(self):
        offset = 36 + 13 * len(self.objects)
        if not self.link_names or self.last is None or len(self.last) != offset + 7 * len(self.link_names) + 8:
            return None
        out = dict(zip(self.link_names, self.last[offset:-8].reshape(-1, 7)))
        for i, name in enumerate(self.objects):
            start = 36 + 13 * i
            out[name] = self.last[start:start + 7]
        return out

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
