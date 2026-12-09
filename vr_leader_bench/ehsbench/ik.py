"""Inverse kinematics for the B601-RS's `pinch` site (between the finger pads), on its MuJoCo follower model.

Damped least squares over joint1..joint6, position and orientation, clamped to the joint limits. The model is
assets/robots/b601rs/b601rs.xml, the arm Isaac Lab builds from the same MJCF, with its base moved to the env
frame's base pose; so IK targets are env-frame poses.

Gripper orientations: ``down`` is the pinch frame at the ready pose: approach (+x of the site) straight down,
fingers closing along world y. ``grasp_rotation(yaw, tilt)`` leans the approach ``tilt`` towards +x (the hand
behind and above the object, as seen from the robot), then turns it ``yaw`` about world z.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..robots import ASSETS
from .geometry import ROBOT_BASE

READY = np.array([0.0, 1.7467, 1.5104, -1.3345, 0.0, 0.0])   # robots/b601rs.py READY
MJCF = ASSETS / "robots" / "b601rs" / "b601rs.xml"


class ArmIK:
    def __init__(self, mjcf=MJCF, base_pos=ROBOT_BASE, base_quat_wxyz=(1.0, 0.0, 0.0, 0.0)):
        import mujoco

        self.mujoco = mujoco
        spec = mujoco.MjSpec.from_file(str(mjcf))
        spec.body("base_link").pos = base_pos
        spec.body("base_link").quat = base_quat_wxyz
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        ids = [self.model.joint(f"joint{i}").id for i in range(1, 7)]
        self.qpos_adr = [self.model.jnt_qposadr[i] for i in ids]
        self.dof_adr = [self.model.jnt_dofadr[i] for i in ids]
        self.site = self.model.site("pinch").id
        self.low, self.high = self.model.jnt_range[ids].T
        self.down = self.fk(READY)[1]

    def fk(self, qpos):
        self.data.qpos[self.qpos_adr] = qpos
        self.mujoco.mj_kinematics(self.model, self.data)
        self.mujoco.mj_comPos(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def body_pose(self, qpos, body: str):
        self.fk(qpos)
        b = self.model.body(body).id
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def solve(self, target_pos, target_rot, start, iters: int = 300) -> tuple[np.ndarray, float, float]:
        """Joints reaching (target_pos, target_rot) from ``start``. Returns (q, position error m, angle error rad)."""
        qpos = np.clip(np.asarray(start, float), self.low, self.high)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        target_pos = np.asarray(target_pos, float)
        for _ in range(iters):
            pos, rot = self.fk(qpos)
            rot_error = 0.5 * sum(np.cross(rot[:, i], target_rot[:, i]) for i in range(3))
            error = np.concatenate([target_pos - pos, rot_error])
            if np.linalg.norm(error) < 1e-6:
                break
            self.mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            jac = np.vstack([jacp[:, self.dof_adr], jacr[:, self.dof_adr]])
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
            qpos = np.clip(qpos + np.clip(step, -0.2, 0.2), self.low, self.high)
        pos, rot = self.fk(qpos)
        angle = Rotation.from_matrix(rot.T @ target_rot).magnitude()
        return qpos, float(np.linalg.norm(target_pos - pos)), float(angle)

    def reach(self, target_pos, target_rot, start, tol=(1.5e-3, 0.02)):
        """``solve`` from ``start``, then from READY, then from READY with the wrist rolled (joint6) a quarter and
        half a turn either way: near the edge of the workspace a far-off wrist roll is a poor seed. Returns q or
        None."""
        seeds = [np.asarray(start, float), READY]
        for roll in (0.8, -0.8, 1.5, -1.5):
            seed = READY.copy()
            seed[5] = roll
            seeds.append(seed)
        for seed in seeds:
            q, perr, aerr = self.solve(target_pos, target_rot, seed)
            if perr < tol[0] and aerr < tol[1]:
                return q
        return None

    def grasp_rotation(self, yaw: float = 0.0, tilt: float = 0.0, twist: float = 0.0) -> np.ndarray:
        """Approach leaned ``tilt`` rad towards +x, turned ``yaw`` about world z; then ``twist`` about the approach
        (anticlockwise seen from behind the hand, i.e. from above when vertical)."""
        lean = Rotation.from_euler("z", yaw) * Rotation.from_euler("y", -tilt)
        approach = lean.apply(self.down[:, 0])
        spin = Rotation.from_rotvec(-approach * twist)   # +twist turns the fingers anticlockwise seen from above
        return (spin * lean).as_matrix() @ self.down
