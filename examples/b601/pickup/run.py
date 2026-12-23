"""Scripted B601 pickups through the Isaac Lab Arena follower backend: checks the B601 scene is solvable.

Grasp of the cap from above with the parallel gripper (vertical for the DM, tilted 20 degrees for the RS, see
TILT_DEG): pinch point above the cap, fingers straddling it along world y, descend, close, lift 8 cm. IK runs on the
MuJoCo follower model of the same arm (assets/robots/<robot>/<robot>.xml, `pinch` site).
No ROS. Run with Arena's Python (pin the GPU first, see the README):

    PYTHONPATH=$PWD <arena>/.venv/bin/python -m examples.b601.pickup.run --seeds 0 1 2 3 4 [--robot b601rs] [--scene room] [--realtime]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

CAP_GRIP_DEPTH = 0.010  # pinch point below the cap's origin (its top face)
APPROACH_HEIGHT = 0.04  # higher is out of joint limits for the far rows with the gripper straight down
LIFT = 0.08
GRIPPER_OPEN, GRIPPER_CLOSED = 0.05, 0.0
JOINT_SPEED = 1.0  # rad/s while moving between waypoints
# Approach axis tilted from vertical, back about world y. The B601-RS's joint4 stops at -1.39 rad (MotorBridge Studio's
# limit), which rules out a vertical gripper more than ~2 cm above the cap; 20 degrees reaches the rack from the cap to
# 8 cm above it. The DM grasps vertically.
TILT_DEG = {"b601": 0.0, "b601rs": 20.0}
TASKS = {"b601": "b601_pickup", "b601rs": "b601rs_pickup"}


class ArmIK:
    """Damped least squares on the six arm joints: position and orientation of the `pinch` site."""

    def __init__(self, mjcf: str, base_pos, base_quat_wxyz):
        import mujoco

        self.mujoco = mujoco
        spec = mujoco.MjSpec.from_file(mjcf)
        spec.body("base_link").pos = base_pos
        spec.body("base_link").quat = base_quat_wxyz
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        ids = [self.model.joint(f"joint{i}").id for i in range(1, 7)]
        self.qpos_adr = [self.model.jnt_qposadr[i] for i in ids]
        self.dof_adr = [self.model.jnt_dofadr[i] for i in ids]
        self.site = self.model.site("pinch").id
        self.low, self.high = self.model.jnt_range[ids].T

    def fk(self, qpos):
        self.data.qpos[self.qpos_adr] = qpos
        self.mujoco.mj_kinematics(self.model, self.data)
        self.mujoco.mj_comPos(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, target_pos, target_rot, start, iters=400):
        qpos = np.clip(np.asarray(start, float), self.low, self.high)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iters):
            pos, rot = self.fk(qpos)
            error = np.concatenate([target_pos - pos, 0.5 * sum(np.cross(rot[:, i], target_rot[:, i]) for i in range(3))])
            self.mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            jac = np.vstack([jacp[:, self.dof_adr], jacr[:, self.dof_adr]])
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
            qpos = np.clip(qpos + np.clip(step, -0.2, 0.2), self.low, self.high)
            if np.linalg.norm(error) < 1e-5:
                break
        pos, rot = self.fk(qpos)
        return qpos, np.linalg.norm(target_pos - pos)


def move(backend, goal_arm, gripper, extra_steps=0):
    """Joint-space move at JOINT_SPEED, then hold for ``extra_steps``."""
    start = backend.joint_targets()
    goal = np.append(goal_arm, gripper)
    steps = max(1, int(np.ceil(np.abs(goal[:-1] - start[:-1]).max() / (JOINT_SPEED * backend.control_dt))))
    for i in range(1, steps + 1):
        backend.step(start + (goal - start) * i / steps)
    for _ in range(extra_steps):
        backend.step(goal)


def close_steps(backend) -> int:
    """Control steps to hold the closed target: the gripper's full stroke at its max_speed (task.json), plus 0.5 s."""
    gripper = backend.profile.gripper_joint
    actuator = next(j["actuator"] for j in backend.spec["robot"]["joints"] if j["name"] == gripper)
    stroke_s = (GRIPPER_OPEN - GRIPPER_CLOSED) / actuator["max_speed"] if "max_speed" in actuator else 0.3
    return int(np.ceil((stroke_s + 0.5) / backend.control_dt))


def pickup(backend, ik, seed, tilt_deg: float = 0.0) -> dict:
    spec = backend.spec
    backend.reset(seed)
    t_tube = backend.tube.data.root_pos_w.torch[0].cpu().numpy() - backend._origin
    center = t_tube + np.array(spec["tube"]["cap_in_body_frame"]["pos"]) - (0.0, 0.0, CAP_GRIP_DEPTH)
    from scipy.spatial.transform import Rotation

    down_rot = ik.fk(np.asarray(backend.profile.ready, float))[1]  # pointing straight down, fingers along y
    ready_rot = Rotation.from_euler("y", -tilt_deg, degrees=True).as_matrix() @ down_rot
    q = backend.joint_targets()[:6]
    path = []
    for z in (0.0, *np.linspace(APPROACH_HEIGHT, 0.0, 9)[:-1][::-1]):  # grasp pose first, then up: the high points are the hard ones
        q, error = ik.solve(center + (0.0, 0.0, z), ready_rot, q)
        assert error < 2e-3, f"IK: unreachable {np.round(center, 4).tolist()} at +{z:.2f} m (error {error:.4f})"
        path.append(q)
    path = path[::-1]  # top of the approach down to the grasp pose
    q = path[-1]
    move(backend, path[0], GRIPPER_OPEN, 10)
    for q in path[1:]:
        move(backend, q, GRIPPER_OPEN)
    move(backend, q, GRIPPER_OPEN, 10)
    move(backend, q, GRIPPER_CLOSED, close_steps(backend))
    grasped_jaws = backend._jaws_on_tube()
    for z in np.linspace(0.0, LIFT, 11)[1:]:
        q, _ = ik.solve(center + (0.0, 0.0, z), ready_rot, q)
        move(backend, q, GRIPPER_CLOSED)
    held = 0
    for _ in range(int(0.5 / backend.control_dt) + 10):  # the follower needs success held for 0.5 s
        backend.step(backend.joint_targets())
        held = held + 1 if backend.check() else 0
    return {"seed": seed, "slot": backend.slot, "jaws_at_close": grasped_jaws, "jaws": backend._jaws_on_tube(),
            "lift_needed_cm": round(backend._lift_needed() * 100, 2), "success": held * backend.control_dt >= 0.5}


def pace_to_wall_clock(backend) -> None:
    """Make each backend.step take at least one control period of wall-clock time."""
    import time

    step = backend.step

    def paced_step(targets):
        start = time.perf_counter()
        step(targets)
        time.sleep(max(0.0, backend.control_dt - (time.perf_counter() - start)))

    backend.step = paced_step


def save_frames(backend, prefix: Path) -> None:
    """Write each camera's current image to ``<prefix>_<camera>.png``."""
    from PIL import Image

    prefix.parent.mkdir(parents=True, exist_ok=True)
    backend.env.unwrapped.sim.render()
    for name, camera in backend.camera_sensors.items():
        rgb = camera.data.output["rgb"].torch[0, ..., :3].cpu().numpy()
        Image.fromarray(rgb).save(f"{prefix}_{name}.png")


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=tuple(TASKS), default="b601", help="b601 (DM) or b601rs (RS).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--scene", choices=("bench", "room"), default="bench")
    parser.add_argument("--frames", type=Path, help="Save the rear and wrist camera images after each pickup here.")
    parser.add_argument("--realtime", action="store_true", help="Pace control steps to wall-clock time, to watch.")
    args = parser.parse_args(argv)
    from .backend import ArenaBackend
    from ehsbench.paths import ASSETS

    backend = ArenaBackend(args.robot, TASKS[args.robot], headless=not args.gui, cameras=args.frames is not None,
                           scene=args.scene)
    if args.realtime:
        pace_to_wall_clock(backend)
    base = backend.spec["robot"]["base"]
    ik = ArmIK(str(ASSETS / "robots" / args.robot / f"{args.robot}.xml"), base["pos"], base["quat_wxyz"])
    results = []
    for seed in args.seeds:
        try:
            result = pickup(backend, ik, seed, TILT_DEG[args.robot])
            if args.frames is not None:
                save_frames(backend, args.frames / f"seed{seed}_after")
        except AssertionError as error:
            result = {"seed": seed, "slot": backend.slot, "success": False, "error": str(error)}
        results.append(result)
        print("PICKUP", result, flush=True)
    passed = sum(result["success"] for result in results)
    print(f"PICKUP {passed}/{len(results)} succeeded", flush=True)
    backend.close()
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
