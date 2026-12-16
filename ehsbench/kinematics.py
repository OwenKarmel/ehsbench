"""Kinematics of the B601-RS's `pinch` site (between the finger pads), read from the model Isaac Lab converts.

The kinematic chain (body offsets, hinge axes, joint limits, the pinch site) is parsed from
assets/robots/b601rs/b601rs.xml, the same file arena/robot_assets.py hands to Isaac Lab's MJCF converter, with the
base moved to wherever the arm is mounted (ehsbench.rig.arm_ik gives each arm of the rig in the table frame); so
targets are poses in that frame. Planning works without a simulator.
tests/test_kinematics.py checks forward kinematics against MuJoCo's on the same file (recorded values).

Inverse kinematics is damped least squares over joint1..joint6, position and orientation, clamped to the joint
limits.

Gripper orientations: ``down`` is the pinch frame at the ready pose: approach (+x of the site) straight down,
fingers closing along world y, with the base facing +x. ``grasp_rotation(yaw, tilt)`` leans the approach ``tilt`` towards +x (the hand
behind and above the object, as seen from the robot), then turns it ``yaw`` about world z.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from struct import pack

import numpy as np
from scipy.spatial.transform import Rotation

from .robot import ARM_JOINTS, MJCF, READY

_IDENTITY = np.eye(3)
SITE = "pinch"
REFERENCE_BASE = (-0.30, 0.0, 0.824)
"""The base pose tests/data's MuJoCo values were recorded at (the single-arm pickup task's); the default here."""


def _floats(text: str | None, default) -> np.ndarray:
    return np.array([float(v) for v in text.split()]) if text else np.array(default, float)


def _rot_wxyz(q) -> np.ndarray:
    w, x, y, z = q
    return Rotation.from_quat([x, y, z, w]).as_matrix()


@dataclass(frozen=True)
class _Link:
    """One body on the way from the base to the site: its fixed offset in its parent, then an optional hinge."""
    name: str
    pos: np.ndarray
    rot: np.ndarray
    joint: str | None = None
    axis: np.ndarray | None = None
    joint_pos: np.ndarray | None = None
    limits: tuple[float, float] | None = None


def _chain(mjcf, site: str) -> tuple[list[_Link], np.ndarray, np.ndarray]:
    """The bodies from the first world body to the body holding ``site``, and the site's pose in that body."""
    root = ET.parse(mjcf).getroot()
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("angle", "degree") != "radian":
        raise ValueError(f"{mjcf}: joint ranges must be in radians")

    def find(body, path):
        path = path + [body]
        for element in body:
            if element.tag == "site" and element.get("name") == site:
                return path, element
            if element.tag == "body":
                found = find(element, path)
                if found:
                    return found
        return None

    for top in root.find("worldbody").findall("body"):
        found = find(top, [])
        if found:
            break
    else:
        raise ValueError(f"{mjcf}: no site {site!r}")
    bodies, site_element = found

    links = []
    for body in bodies:
        if body.get("euler") or body.get("axisangle") or body.get("xyaxes") or body.get("zaxis"):
            raise ValueError(f"{mjcf}: body {body.get('name')} uses an orientation other than quat")
        hinges = [j for j in body.findall("joint") if j.get("type", "hinge") == "hinge"]
        if len(hinges) > 1:
            raise ValueError(f"{mjcf}: body {body.get('name')} has more than one hinge")
        joint = hinges[0] if hinges else None
        links.append(_Link(
            name=body.get("name"), pos=_floats(body.get("pos"), (0, 0, 0)),
            rot=_rot_wxyz(_floats(body.get("quat"), (1, 0, 0, 0))),
            joint=joint.get("name") if joint is not None else None,
            axis=_floats(joint.get("axis"), (0, 0, 1)) / np.linalg.norm(_floats(joint.get("axis"), (0, 0, 1)))
            if joint is not None else None,
            joint_pos=_floats(joint.get("pos"), (0, 0, 0)) if joint is not None else None,
            limits=tuple(_floats(joint.get("range"), (-np.pi, np.pi))) if joint is not None else None))
    return links, _floats(site_element.get("pos"), (0, 0, 0)), _rot_wxyz(_floats(site_element.get("quat"), (1, 0, 0, 0)))


def _cross_rows(a, b):
    """Cross products of matching rows of two (n, 3) matrices."""
    x, y, z = a.T
    u, v, w = b.T
    return np.array((y*w - z*v, z*u - x*w, x*v - y*u)).T


class ArmIK:
    def __init__(self, mjcf=MJCF, base_pos=REFERENCE_BASE, base_quat_wxyz=(1.0, 0.0, 0.0, 0.0)):
        links, self.site_pos, self.site_rot = _chain(mjcf, SITE)
        base = links[0]
        links[0] = _Link(base.name, np.asarray(base_pos, float), _rot_wxyz(base_quat_wxyz), base.joint, base.axis,
                         base.joint_pos, base.limits)
        self.links = links
        joints = [link.joint for link in links if link.joint]
        if tuple(joints) != ARM_JOINTS:
            raise ValueError(f"{mjcf}: hinges to {SITE!r} are {joints}, expected {list(ARM_JOINTS)}")
        self.low, self.high = np.array([link.limits for link in links if link.joint]).T
        self._axes = np.stack([link.axis for link in links if link.joint])
        self._centered = not any(link.joint_pos.any() for link in links if link.joint)
        self._native = None
        self.down = self.fk(READY)[1]
        self._grasp = None
        if os.getenv("EHSBENCH_REALTIME"):
            from ._native_ik import for_arm

            self._native = for_arm(self)

    def _frames(self, qpos):
        """World pose (position, rotation) of every link, and of each hinge as (anchor, world axis)."""
        pos, rot = np.zeros(3), np.eye(3)
        frames, hinges = {}, []
        # SciPy evaluates a batch of rotations with a single Python call.
        angles = np.asarray(qpos, float)[:len(self._axes), None]
        if len(angles) != len(self._axes):
            raise ValueError(f"Expected at least {len(self._axes)} joint coordinates")
        turns = iter(Rotation.from_rotvec(self._axes * angles).as_matrix())
        for link in self.links:
            pos, rot = pos + rot @ link.pos, rot @ link.rot
            if link.joint:
                anchor = pos if self._centered else pos + rot @ link.joint_pos
                axis = rot @ link.axis
                rot = rot @ next(turns)
                if not self._centered:
                    pos = anchor + rot @ (-link.joint_pos)
                hinges.append((anchor, axis))
            frames[link.name] = (pos, rot)
        return frames, hinges, (pos + rot @ self.site_pos, rot @ self.site_rot)

    def fk(self, qpos):
        """The pinch site's world position and rotation matrix at arm joints ``qpos``."""
        if self._native is not None:
            pose = self._native.fk(qpos)
            if pose is not None:
                return pose
        _, _, (pos, rot) = self._frames(qpos)
        return pos.copy(), rot.copy()

    def body_pose(self, qpos, body: str):
        frames, _, _ = self._frames(qpos)
        pos, rot = frames[body]
        return pos.copy(), rot.copy()

    def jacobian(self, qpos) -> np.ndarray:
        """6 x 6: the pinch site's linear (rows 0-2) and angular (rows 3-5) velocity per joint velocity."""
        _, hinges, (site, _) = self._frames(qpos)
        return self._jacobian(hinges, site)

    @staticmethod
    def _jacobian(hinges, site):
        anchors, axes = np.asarray(hinges).transpose(1, 0, 2)
        return np.concatenate((_cross_rows(axes, site - anchors), axes), axis=1).T

    def solve(self, target_pos, target_rot, start, iters: int = 300) -> tuple[np.ndarray, float, float]:
        """Joints reaching (target_pos, target_rot) from ``start``. Returns (q, position error m, angle error rad)."""
        qpos = np.clip(np.asarray(start, float), self.low, self.high)
        target_pos = np.asarray(target_pos, float)
        solved = self._native.solve(target_pos, target_rot, qpos, iters) if self._native is not None else None
        if solved is None:
            solved = self._iterate(target_pos, target_rot, qpos, iters)
        pos, rot = self.fk(solved)
        relative = rot.T @ target_rot
        # For the pinned SciPy wheel this stricter orthogonality check and a
        # positive determinant guarantee no projection would be requested.
        # Keep SciPy's ordinary validation for noisy or reflected targets.
        if (self._native is not None and type(relative) is np.ndarray
                and relative.shape == (3, 3) and relative.dtype == np.float64
                and np.abs(relative @ relative.T - _IDENTITY).max() < 1e-13
                and np.linalg.det(relative) > 0):
            angle = Rotation.from_matrix(relative, assume_valid=True).magnitude()
        else:
            angle = Rotation.from_matrix(relative).magnitude()
        return solved, float(np.linalg.norm(target_pos - pos)), float(angle)

    def _iterate(self, target_pos, target_rot, qpos, iters):
        damping = 1e-4 * np.eye(6)
        history = {}
        path = []
        for i in range(iters):
            # Unreachable targets can get stuck at a stop or in a short
            # cycle. From identical bits the deterministic update repeats,
            # so return the same phase the full iteration budget would give.
            if i >= 8:
                key = qpos.tobytes()
                if key in history:
                    first = history[key]
                    period = len(path) - first
                    qpos = path[first + (iters - i) % period]
                    break
                if len(path) == 512:
                    history.clear()
                    path.clear()
                history[key] = len(path)
                path.append(qpos)
            # Both the error and the Jacobian use this same chain evaluation.
            _, hinges, (pos, rot) = self._frames(qpos)
            rot_error = 0.5 * _cross_rows(rot.T, target_rot.T).sum(axis=0)
            error = np.concatenate([target_pos - pos, rot_error])
            if np.linalg.norm(error) < 1e-6:
                break
            jac = self._jacobian(hinges, pos)
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping, error)
            qpos = np.clip(qpos + np.clip(step, -0.2, 0.2), self.low, self.high)
        return qpos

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
        # A straight motion can keep the same angles through many solves.
        # Reuse only the exact rotation, never the joint solution. Include
        # signed zero and the current reference frame in the key.
        key = None
        if self._native is not None and all(type(v) in (float, np.float64) for v in (yaw, tilt, twist)):
            key = (pack("ddd", yaw, tilt, twist), self.down.tobytes())
            cached = self._grasp
            if cached is not None and key == cached[0]:
                return cached[1].copy()
        lean = Rotation.from_euler("z", yaw) * Rotation.from_euler("y", -tilt)
        approach = lean.apply(self.down[:, 0])
        spin = Rotation.from_rotvec(-approach * twist)   # +twist turns the fingers anticlockwise seen from above
        matrix = (spin * lean).as_matrix() @ self.down
        if key is not None:
            self._grasp = key, matrix.copy()
        return matrix
