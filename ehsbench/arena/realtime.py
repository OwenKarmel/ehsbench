"""Adapt the EHSBench control API to the shared physics accelerator."""

from __future__ import annotations

import os
import struct
from functools import partial

from .accelerator import Accelerator


def _pending_predicate(base, term):
    """Check the live Arena runner, including replacements made after reset."""
    tracker = base.progress_tracker
    try:
        if (tracker.num_envs != 1 or tracker._subtask_runners or tracker._tracked_event_runners
                or tracker._requires_step_index or tracker.subtasks_are_sequential
                or tracker.desired_subtask_success_state is not None
                or len(tracker.runners) != 1 or base._task_progress_step != base.common_step_counter - 1):
            return False
        runner = tracker.runners[0]
        chains = runner.predicate_chains
        if len(chains) != 1 or runner._consecutive_step_requirements:
            return False
        name, chain = next(iter(chains.items()))
        if len(chain) != 1 or chain[0][0] is not term or chain[0][1] != 1.0:
            return False
        flags = [tracker.is_complete(), runner.current_predicate_index[name],
                 base.episode_length_buf, tracker._last_processed_step]
        # Combine the four device scalars into one blocking read. The
        # common dtype for Arena's boolean and integer flags is integral.
        if getattr(flags[0], "is_cuda", False) and all(
            flag.device == flags[0].device and flag.shape == (1,) for flag in flags
        ):
            import torch
            complete, index, tick, last = torch.cat(flags).tolist()
        else:
            complete, index, tick, last = (int(f[0]) for f in flags)
        return not complete and index == 0 and 1 < tick < base.max_episode_length and last == tick - 1
    except (AttributeError, IndexError, KeyError, TypeError):
        return False


class _JointUpdate:
    """Reuse the Lab acceleration kernel launch when all its inputs are stable."""

    def __init__(self, arm, kernel):
        self.arm = arm
        self.data = arm.data
        self.kernel = kernel
        self.key = object()
        self.signature = None
        self.arm_update = arm.update
        self.data_update = arm.data.update

    @staticmethod
    def _layout(array):
        return array.ptr, array.shape, array.strides, array.dtype, array.device

    def update(self, dt):
        # The pinned Articulation.update calls data.update, which advances
        # the timestamp and refreshes joint_acc. Let Lab create the proxies
        # on the first read and respect any newly installed update hooks.
        data = self.arm.data
        if (data is not self.data or self.arm.update != self.arm_update
                or data.update != self.data_update or data._joint_acc_ta is None):
            self.arm.update(dt)
            return
        now = data._sim_timestamp + dt
        acc = data._joint_acc
        elapsed = now - acc.timestamp
        if not elapsed > 0:
            self.arm.update(dt)
            return
        data._sim_timestamp = now
        vel = data.joint_vel
        prev = data._previous_joint_vel
        cache = data._read_launch_cache
        # Warp records pointers and by-value scalars in the command. The
        # kernel receives float32 elapsed time, even on a reset or a new dt.
        dim = (data._num_instances, data._num_joints)
        signature = (dim, self._layout(vel.warp), self._layout(prev), self._layout(acc.data),
                     struct.pack("f", elapsed))
        if signature != self.signature:
            cache.clear(self.key)
            self.signature = signature
        # Launch every tick. The same kernel writes both joint_acc and
        # the velocity history used by the next finite difference.
        cache.launch(self.key, self.kernel, dim=dim, inputs=[vel, prev, elapsed], outputs=[acc.data])
        acc.timestamp = now


def _arm_update(arm):
    try:
        from isaaclab_physx.assets.articulation.articulation import Articulation
        from isaaclab_physx.assets.articulation.articulation_data import ArticulationData
        from isaaclab_physx.assets.articulation.kernels import get_joint_acc_from_joint_vel

        data = arm.data
        if (type(arm) is Articulation and type(data) is ArticulationData
                and getattr(arm.update, "__func__", None) is Articulation.update
                and getattr(data.update, "__func__", None) is ArticulationData.update
                and callable(data._read_launch_cache.clear) and callable(data._read_launch_cache.launch)
                and hasattr(data, "_joint_acc_ta") and hasattr(data, "_previous_joint_vel")
                and hasattr(data, "_joint_acc") and hasattr(data, "_joint_vel")):
            return _JointUpdate(arm, get_joint_acc_from_joint_vel)
    except (ImportError, AttributeError):
        pass
    return arm


class Realtime(Accelerator):
    """Headless EHSBench control. Arena manages resets, settling and episode boundaries."""

    _readback = None
    _fast_assets = None
    seal_pose_checks = 0
    _seal_buffer = None

    def __init__(self, env, directory: str):
        import torch
        import warp as wp

        base = env.env.unwrapped
        if base.num_envs != 1 or base._physics_handles_decimation:
            raise RuntimeError("The control adapter requires one environment with Lab decimation")
        self._fast_control = (os.environ.get("EHSBENCH_PHYSX", "accelerated") == "accelerated"
                              and (os.environ.get("ISAAC_ACCELERATOR_CROSS_ARM") == "1"
                                   or os.environ.get("ISAAC_ACCELERATOR_SEAL") == "1"))
        self._state = StateReader(env, batch=self._fast_control)
        self._env = env
        self._stream_term = getattr(env, "_success_term", None)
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
        self._both = None
        self._targets = []
        offset = 0
        for name, arm in env.arms.items():
            target = arm.data.joint_pos_target.torch
            end = offset + target.shape[1]
            if env.joint_ids[name] != list(range(target.shape[1])):
                raise RuntimeError("Position targets must be in native joint order")
            self._targets.append((arm.root_view, target, wp.from_torch(target), slice(offset, end)))
            offset = end
        # A combined view is safe for writes only after its prim paths
        # are checked against the same left-to-right order as the action.
        if (self._state.batched and len(self._targets) == 2
                and all(target.shape == (1, 9) for _, target, _, _ in self._targets)
                and callable(getattr(self._state.articulations, "set_dof_position_targets", None))):
            self._fast_assets = [*(_arm_update(arm) for arm in env.arms.values()),
                                 *(env.scene[k] for k in self._state.objects)]
            self._both = self._state.articulations
            self._both_ids = wp.array([0, 1], dtype=wp.int32, device=base.device)
            self._command = torch.empty((2, 9), dtype=torch.float32, device=base.device)
            self._command_wp = wp.from_torch(self._command)
        super().__init__(base.device, directory)
        self._readback = getattr(self._engine, "mesh_readback", None) if self._fast_control else None

    def read(self, env):
        return self._state.read(env)

    def finish_readback(self):
        if self._readback:
            self._readback(False)

    def update_seal(self, seal):
        """Read the two ordered poses for this substep before applying the brake."""
        state = self._state
        if not state.batched or state.objects[:2] != ["vessel", "cap"]:
            return seal.update()
        poses = state._view(2)
        self.finish_readback()
        batch = poses.reshape(-1, 7)[:2]
        if batch.size(0) != 2:
            # A one-row source would broadcast the vessel pose to the cap.
            return seal.update()
        cached = self._seal_buffer
        if cached is None or cached[0].dtype != batch.dtype:
            import torch

            # The destination survives changes to the source views at reset.
            # Allocate a normal tensor even if this step runs in inference mode.
            with torch.inference_mode(False):
                try:
                    host = torch.empty((2, 7), dtype=batch.dtype, device="cpu", pin_memory=batch.is_cuda)
                except RuntimeError:
                    host = torch.empty((2, 7), dtype=batch.dtype, device="cpu")
            self._seal_buffer = cached = (host, host.numpy())
        host, array = cached
        # Synchronize before observing. astype also keeps a previous observer's
        # snapshot independent from the next write to the staging buffer.
        host.copy_(batch)
        pair = array.astype(float)
        if getattr(self._env, "contact_audit", False):
            # Mirror Seal.update's two separate reads during fidelity runs.
            # Compare payload bytes, including the sign of zero, before the
            # observer mutates the unwrapped angle or the USD drive.
            import torch
            import warp as wp

            separate = torch.cat([wp.to_torch(v.get_transforms()).reshape(1, 7)
                                  for v in seal.views]).cpu().numpy().astype(float)
            if pair.tobytes() != separate.tobytes():
                raise RuntimeError(f"Seal pose mismatch on read {self.seal_pose_checks + 1}")
            self.seal_pose_checks += 1
        seal.observe(*pair)
        if self._readback:
            self._readback(True)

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
        if self._both is not None and self._fast_control:
            # Keep Lab's individual targets current for asset updates, resets
            # and clients that inspect them between ticks.
            self._command.copy_(action.reshape(2, 9))
            for _, target, _, joints in self._targets:
                target.copy_(action[:, joints])
            self._both.set_dof_position_targets(self._command_wp, self._both_ids)
            return
        for view, target, buffer, joints in self._targets:
            target.copy_(action[:, joints])
            view.set_dof_position_targets(buffer, self._ids)

    def _advance_progress(self, base) -> bool:
        """Return True only for a pending nonterminal tick before timeout."""
        term = getattr(self._env, "_success_term", None)
        if not (getattr(self, "_fast_control", False) and term is not None and _pending_predicate(base, term)):
            # Timeout, first step, resets and custom sequences stay managed.
            base.update_task_progress()
            return False

        if term is getattr(self, "_stream_term", None):
            # The built-in predicate is computed on the host. A false result
            # needs no round trip through a throwaway CUDA boolean.
            outcome = None
            won = self._env._measure_success()
        else:
            outcome = term(base)
            won = bool(outcome[0])
        if not won:
            # A false result leaves the score, event history, task success
            # and predicate index unchanged. Arena snapshots both counters.
            base.progress_tracker._last_processed_step.copy_(base.episode_length_buf)
            base._task_progress_step = base.common_step_counter
            return True

        # Let Arena advance and record the successful transition without
        # evaluating the live predicate twice or carrying it across a reset.
        if outcome is None:
            import torch
            outcome = torch.ones(1, dtype=torch.bool, device=base.device)
        self._env._success_snapshot = outcome
        try:
            base.update_task_progress()
        finally:
            self._env._success_snapshot = None
        return False

    def control_step(self, action):
        """Run a live command and evaluate the same two EHSBench termination conditions."""
        owner = self._env
        gym = owner.env
        if not self._stream:
            return self.step(gym, action)
        base = gym.unwrapped
        self._write(action)
        # On the last fetch, queue the progress predicate's device read
        # before the next mesh grid. A seal reads before every substep.
        readback = self._readback if getattr(owner, "seal", None) is None else None
        try:
            for i in range(base.cfg.decimation):
                if readback and i == base.cfg.decimation - 1:
                    readback(True)
                base.sim.step(render=False)
            # Arena advances the success predicate exactly once per tick. The
            # predicate reads the live PhysX tensors and caches the public state.
            base.common_step_counter += 1
            base.episode_length_buf += 1
            ongoing = self._advance_progress(base)
        finally:
            if readback:
                readback(False)
        if not ongoing and (bool(base.progress_tracker.is_complete()[0])
                            or int(base.episode_length_buf[0]) >= base.max_episode_length):
            # Hand this same tick to the managed episode boundary. Gym adds
            # these counters itself. Arena deduplicates update_task_progress
            # by common_step_counter and performs its usual autoreset.
            base.common_step_counter -= 1
            base.episode_length_buf -= 1
            return self.step(gym, action, advanced=True)

        # No rewards or interval events are installed. The EHSBench control
        # API needs neither Gym's training observations nor the recorder.
        assets = self._fast_assets if self._fast_assets and self._fast_control else self._assets
        for asset in assets:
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

    batched = False

    def __init__(self, env, *, batch=False):
        self.objects = list(env._objects())
        self.arms = list(env.arms)
        self.last = None
        self._packing = None
        self._warmup = 3
        self._capture_supported = True
        self.link_names = []
        sources = self._batch_views(env) if batch else None
        self.batched = sources is not None
        if self.batched:
            self.sources = sources
        else:
            self.sources = [env.arms[arm].root_view.get_dof_positions for arm in self.arms]
            self.sources.extend(env.arms[arm].root_view.get_dof_velocities for arm in self.arms)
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

    def _batch_views(self, env):
        """Reuse the same ordered links and filters in six PhysX calls per tick."""
        sensors = [env.scene[f"{arm}_contact_{jaw}"] for arm in self.arms for jaw in ("fixed", "moving")]
        if len(sensors) != 4 or self.objects[:2] != ["vessel", "cap"]:
            return None
        try:
            sim = sensors[0]._physics_sim_view
            arms = [env.arms[name].root_view.prim_paths for name in self.arms]
            objects = [env.scene[name].root_view.prim_paths for name in self.objects]
            jaws = [s.contact_view.sensor_paths for s in sensors]
            if (any(len(paths) != 1 for paths in arms + objects + jaws)
                    or any(s.contact_view.sensor_count != 1 or s.contact_view.filter_count != 2 for s in sensors)):
                return None
            aa, oo, jj = ([paths[0] for paths in rows] for rows in (arms, objects, jaws))
            if any(len(set(paths)) != len(paths) for paths in (aa, oo, jj)):
                return None
            filters = [s.contact_view.filter_paths[0] for s in sensors]
            if any(list(paths) != oo[:2] for paths in filters):
                return None
            a = sim.create_articulation_view(aa)
            o = sim.create_rigid_body_view(oo)
            c = sim.create_rigid_contact_view(jj, filter_patterns=filters, max_contact_data_count=0)
            if (list(a.prim_paths) != aa or list(o.prim_paths) != oo or list(c.sensor_paths) != jj
                    or c.sensor_count != 4 or c.filter_count != 2 or list(c.filter_paths) != filters):
                return None
            dt = env.env.unwrapped.physics_dt
            self.articulations = a
            return [a.get_dof_positions, a.get_dof_velocities, o.get_transforms, o.get_velocities,
                    partial(c.get_normal_contact_force_matrix, dt=dt),
                    partial(c.get_friction_contact_force_matrix, dt=dt)]
        except (AttributeError, IndexError, TypeError, RuntimeError):
            # Older Lab views may not expose paths or support a list of patterns.
            return None

    def enable_stage_poses(self, env):
        if self.link_names:
            return
        # The public EHSBench state already contains the rigid object rows.
        # Insert the optional link transforms just before the force
        # sources. This also captures the last visible state before autoreset.
        sources = []
        for name, art in env.scene.articulations.items():
            self.link_names.extend(f"{name}/{link}" for link in art.body_names)
            sources.append(art.root_view.get_link_transforms)
        index = -2 if self.batched else -8
        self.sources[index:index] = sources
        self.buffers[index:index] = [(None, None)] * len(sources)
        self._packing = None
        self._warmup = 3

    def stage_poses(self):
        offset = 36 + 13 * len(self.objects)
        if not self.link_names or self.last is None or len(self.last) != offset + 7 * len(self.link_names) + 8:
            return None
        out = dict(zip(self.link_names, self.last[offset:-8].reshape(-1, 7)))
        for i, name in enumerate(self.objects):
            start = 36 + 13 * i
            out[name] = self.last[start:start + 7]
        return out

    @staticmethod
    def _combine(values):
        import torch

        # Restore pose and velocity per object, optional spectator links,
        # then the force magnitudes for four jaws and two filters.
        objects = torch.cat([values[2].view(-1, 7), values[3].view(-1, 6)], dim=1).reshape(-1)
        forces = (values[-2] + values[-1]).view(4, 2, 3).norm(dim=-1)
        return torch.cat([values[0], values[1], objects, *values[4:-2], forces.flatten()])

    def _capture(self, values):
        import torch

        device = values[0].device
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                output = self._combine(values)
            finally:
                graph.capture_end()
        return graph, output

    def _pack(self, values):
        """Replay only the fixed tensor math, never a physics read or a control decision."""
        import torch

        if not (values[0].is_cuda and self._capture_supported and torch.is_inference_mode_enabled()):
            return self._combine(values)
        if self._packing is None:
            # Settle and warm up the kernels on this exact set of views.
            if self._warmup:
                self._warmup -= 1
                return self._combine(values)
            if torch.cuda.is_current_stream_capturing():
                return self._combine(values)
            try:
                self._packing = self._capture(values)
            except (AttributeError, RuntimeError, TypeError):
                # Graph capture is optional on older PyTorch/CUDA builds.
                self._capture_supported = False
                return self._combine(values)
        graph, output = self._packing
        graph.replay()
        return output

    def _view(self, i):
        import warp as wp

        raw = self.sources[i]()
        previous, value = self.buffers[i]
        try:
            key = (raw.ptr, raw.shape, raw.strides, raw.dtype, raw.device)
        except AttributeError:
            key = None
        if key is None or key != previous:
            # Packing graphs retain layouts as well as device addresses.
            # A seal read can encounter a new view before the next tick.
            self._packing = None
            self._warmup = 3
            value = wp.to_torch(raw).reshape(-1)
            # Flattening a strided source can allocate a copy. Never
            # reuse a cached value that no longer aliases the live view.
            alias = key is not None and value.data_ptr() == raw.ptr
            self.buffers[i] = (key, value) if alias else (None, None)
        return value

    def read(self, env):
        import torch

        from ..tasks import ArmState, BodyState, SceneState

        values = [self._view(i) for i in range(len(self.sources))]
        if self.batched:
            data = self._pack(values).cpu().numpy()
        else:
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
