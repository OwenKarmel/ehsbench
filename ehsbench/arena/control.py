"""Optional single-environment Isaac Lab control optimizations.

The graph covers only tensor math. PhysX data collection and submission of
the updated target are regular Lab calls on every physics substep.
"""

from __future__ import annotations

from copy import copy
import math
import os
import time
from types import SimpleNamespace
import warnings


def _can_capture(term) -> bool:
    if type(term).__name__ != "DifferentialInverseKinematicsAction":
        return False
    if type(term).__module__ != "isaaclab.envs.mdp.actions.task_space_actions":
        return False
    ctrl = term._ik_controller
    if type(ctrl).__name__ != "DifferentialIKController" or type(ctrl).__module__ != "isaaclab.controllers.differential_ik":
        return False
    cfg = ctrl.cfg
    if cfg.command_type != "pose" or cfg.ik_method != "dls" or cfg.joint_limit_avoidance_gain:
        return False
    damping = (cfg.ik_params or {}).get("lambda_val", 0)
    if not math.isfinite(damping) or damping <= 0 or term.num_envs != 1 or not str(term.device).startswith("cuda"):
        return False
    return all(isinstance(ids, list) and ids and all(isinstance(x, int) for x in ids)
               for ids in (term._joint_ids, term._jacobi_joint_ids))


class PoseGraph:
    """Replay Lab's damped least squares controller on fresh live buffers."""

    def __init__(self, term):
        import torch
        import warp as wp

        self.original = term.apply_actions
        self.term = term
        self.torch = torch
        self.data = term._asset.data
        self.targets = term._asset.actuators.target_command
        self.ctrl = term._ik_controller
        self.inputs = self._read()
        if any(not v.is_cuda or v.dtype != torch.float32 for v in self.inputs):
            raise ValueError("Expected CUDA float32 control inputs")
        # Use Lab's own frame transforms and Jacobian correction. Its indexed
        # reads normally allocate an index tensor from a Python list each time.
        # Capture with persistent indices and already materialized input views.
        view = copy(term)
        names = ("body_pos_w", "body_quat_w", "root_pos_w", "root_quat_w", "joint_pos", "body_link_jacobian_w")
        buffers = SimpleNamespace(**{k: SimpleNamespace(torch=x) for k, x in zip(names, self.inputs)})
        view._asset = SimpleNamespace(data=buffers)
        self.ids = torch.as_tensor(term._joint_ids, device=term.device)
        self.joints = wp.from_torch(self.ids.int())
        view._jacobi_joint_ids = torch.as_tensor(term._jacobi_joint_ids, device=term.device)
        self.view = view
        self.diagonal = self.ctrl.cfg.ik_params["lambda_val"] ** 2 * torch.eye(6, device=term.device)
        self.signature = self._config()
        self.replays = 0
        self.disabled = False
        # No PhysX reads or target writes are submitted during warmup.
        stream = torch.cuda.Stream(device=term.device)
        current = torch.cuda.current_stream(term.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._solve()
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result, self.info = self._solve()

    def _config(self):
        t = self.term
        cfg = self.ctrl.cfg
        return (cfg.command_type, cfg.ik_method, cfg.ik_params.get("lambda_val"), cfg.joint_limit_avoidance_gain,
                id(t._ik_controller), t._body_idx, t._jacobi_body_idx, tuple(t._joint_ids), tuple(t._jacobi_joint_ids),
                t.cfg.body_offset is not None, id(t._offset_pos), id(t._offset_rot), id(t._jacobian_b),
                id(self.ctrl._orientation_weight))

    def _read(self):
        d = self.data
        return (d.body_pos_w.torch, d.body_quat_w.torch, d.root_pos_w.torch, d.root_quat_w.torch,
                d.joint_pos.torch, d.body_link_jacobian_w.torch, self.ctrl.ee_pos_des, self.ctrl.ee_quat_des)

    def _solve(self):
        pose, quat = self.view._compute_frame_pose()
        start = self.inputs[4][:, self.ids]
        jacobian = self.view._compute_frame_jacobian()
        j, error = self.ctrl._compute_pose_task(pose, quat, jacobian)
        # torch.inverse uses the same LU inverse. Keep the status tensor in
        # the graph and handle errors after replay, before sending a command.
        inverse, info = self.torch.linalg.inv_ex(j @ j.mT + self.diagonal)
        delta = (j.mT @ inverse @ error.unsqueeze(-1)).squeeze(-1)
        delta = delta + self.ctrl._joint_limit_avoidance(start, j)
        return self.torch.where(quat.norm() != 0, start + delta, start), info

    def __call__(self):
        if self.disabled:
            return self.original()
        current = self._read()
        if self.signature != self._config() or any(
            not a.is_set_to(b) for a, b in zip(current, self.inputs, strict=True)
        ):
            self.disabled = True
            return self.original()
        self.graph.replay()
        if self.info.item():
            self.disabled = True
            return self.original()
        self.targets.set_position_index(value=self.result, joint_ids=self.joints)
        self.replays += 1


def prefill(pool):
    """Prepare the next normal batch only when an explicit reset emptied the pool."""
    if pool is None or pool.num_envs != 1 or pool.remaining or not hasattr(pool, "_solve_and_store"):
        return 0
    size = max(pool.pool_size, 1)
    pool._solve_and_store(size)
    return size


def _camera_refresh_on_demand(env):
    """Let the PhysX scene data backend refresh Fabric on each RTX request.

    Do not throttle the renderer, its generation counter or any sensor. The
    pinned backend forces a transform update from the current physics state
    whenever a camera asks for it. Other display clients may read Fabric
    outside that path, so leave continuous publishing on for them.
    """
    sim = env.sim
    if (sim.has_gui or sim._xr_enabled or sim.visualizers or sim._pending_visualizers
            or not sim.has_offscreen_render or set(sim._render_callbacks) - {"physx_headless_video_pump"}
            or os.getenv("LIVESTREAM", "0") != "0"
            or any(sim.get_setting(key) for key in
                   ("/app/livestream/enabled", "/app/window/enabled", "/isaaclab/video/enabled"))):
        return False
    backend = sim.physics_manager.get_scene_data_backend()
    if (type(backend).__module__ != "isaaclab_physx.physics.physx_manager"
            or type(backend).__name__ != "PhysxSceneDataBackend" or not hasattr(backend, "_update_fabric")):
        return False
    found = False
    for sensor in env.scene.sensors.values():
        renderer = getattr(sensor, "_renderer", None)
        if renderer is None:
            continue
        if (type(renderer).__module__ != "isaaclab_physx.renderers.isaac_rtx_renderer"
                or type(renderer).__name__ != "IsaacRtxRenderer"):
            return False
        found = True
    if found:
        sim.set_setting("/physics/fabricUpdateTransformations", False)
    return found


def prepare(env):
    """Run at explicit reset, never inside the policy loop or an automatic reset."""
    if getattr(env, "num_envs", 0) != 1:
        return
    if os.getenv("EHSBENCH_ON_DEMAND_FABRIC", "1") == "1" and getattr(env, "has_rtx_sensors", False):
        try:
            env._ehsbench_on_demand = _camera_refresh_on_demand(env)
        except (AttributeError, RuntimeError) as exc:
            warnings.warn(f"Leaving continuous Fabric settings unchanged: {exc}", stacklevel=2)
    if os.getenv("EHSBENCH_WARP_COMMANDS", "1") == "1" and str(getattr(env, "device", "")).startswith("cuda"):
        from .commands import prepare_commands

        try:
            prepare_commands(env.scene)
        except (ImportError, AttributeError) as exc:
            warnings.warn(f"Could not prepare all Lab command buffers: {exc}", stacklevel=2)
    if os.getenv("EHSBENCH_CONTROL_GRAPH", "1") == "1":
        for term in getattr(env.action_manager, "_terms", {}).values():
            if isinstance(term.apply_actions, PoseGraph) or not _can_capture(term):
                continue
            try:
                term.apply_actions = PoseGraph(term)
            except (AttributeError, TypeError, RuntimeError, ValueError) as exc:
                warnings.warn(f"Using Lab's original IK controller after graph setup failed: {exc}", stacklevel=2)
    if os.getenv("EHSBENCH_PREFILL_LAYOUTS", "1") == "1" and hasattr(env, "event_manager"):
        try:
            from isaaclab_arena.relations.runtime.placement_events import get_placement_pool

            pool = get_placement_pool(env)
        except (ImportError, AssertionError):
            # Recorded replay and plain Lab environments have no live pool.
            return
        start = time.perf_counter()
        size = prefill(pool)
        if size:
            env._ehsbench_prefill = (size, time.perf_counter() - start)


def pause_hidden_viewport():
    """Headless Kit can still render the 1280 x 720 desktop view on every camera read."""
    if os.getenv("EHSBENCH_DISABLE_VIEWPORT", "1") != "1" or os.getenv("LIVESTREAM", "0") != "0":
        return
    try:
        import carb
        from omni.kit.viewport.utility import get_active_viewport

        settings = carb.settings.get_settings()
        if settings.get("/app/window/enabled") or settings.get("/app/livestream/enabled"):
            return
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.updates_enabled = False
    except (ImportError, AttributeError, RuntimeError) as exc:
        warnings.warn(f"Leaving the default Kit viewport active: {exc}", stacklevel=2)
