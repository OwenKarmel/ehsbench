"""Single SO-101 arm (TheRobotStudio SO-ARM101, MuJoCo Menagerie model) for AutoBio tasks.

Follows the same expert recipe as the YAM port (yam.py) and the AutoBio paper: Cartesian waypoints, IK,
TOPP-RA re-parameterization (topp.Topp), joint position targets at 20 Hz, 500 Hz physics.

What differs from the 6-DOF YAM:

* Five arm joints (pan, lift, elbow, wrist flex, wrist roll). The approach axis must lie in the vertical plane
  through the pan axis, so a full 6-D pose is generally not reachable. `SO101IK` makes position the primary
  task and fits orientation in its null space, then reports the leftover orientation error. Build targets with
  `radial_quat`, which already respects that plane, and the error stays within a few degrees.
* The jaw is asymmetric: the fixed jaw stays put and the moving jaw swings toward it. The `tcp` site sits on the
  fixed jaw's inner face (+Z approach, +Y closing), so a cylinder of radius r is grasped with
  `grasp_tcp(center, quat, r)`.
* State and action are 6 values: five joints in rad, then the gripper joint in rad (0 closed, 1.745 open),
  the same units LeRobot records for the real arm.
"""
import numpy as np
import mujoco
import toppra as ta

from kinematics import Pose, slerp
from topp import Topp
from task import Task, Expert, MODEL_ROOT

ROBOT_PREFIX = "/so101:"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_OPEN = 1.0      # rad; jaw gap ~80 mm at the pads, enough to clear a 50 mL tube cap
GRIPPER_CLOSED = 0.0    # rad; past contact, so the servo squeezes at its 2.94 N m limit
# Gripper 0.20 m above the table, 0.15 m out from the pan axis, tilted 50 degrees, jaws closing sideways (IK).
ARM_READY = np.array([0.0, -1.06, 0.23, 1.53, -1.57])


def quat_from_axes(approach, closing) -> np.ndarray:
    """TCP orientation whose +Z is `approach` and +Y (closing axis) is along `closing`."""
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(closing, float)
    y = y - y.dot(z) * z
    y = y / np.linalg.norm(y)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([np.cross(y, z), y, z]).ravel())
    return quat


def radial_quat(pan_xy, target, tilt: float, closing_sign: float = -1.0) -> np.ndarray:
    """Approach tilted `tilt` rad from vertical, leaning away from the pan axis; jaws close tangentially.

    `closing_sign` picks which side the fixed jaw sits on (+1: robot's right of the object, -1: left).
    The default -1 rolls the wrist to about -90 degrees, which keeps the wrist camera mount on the
    outside; at +90 degrees it hits the upper arm when the arm folds to reach the near rack row.
    """
    radial = np.asarray(target[:2], float) - np.asarray(pan_xy[:2], float)
    radial /= np.linalg.norm(radial)
    approach = (radial[0] * np.sin(tilt), radial[1] * np.sin(tilt), -np.cos(tilt))
    return quat_from_axes(approach, closing_sign * np.array([-radial[1], radial[0], 0.0]))


def axes(quat: np.ndarray) -> np.ndarray:
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def grasp_tcp(center, quat: np.ndarray, radius: float) -> Pose:
    """TCP pose that puts the fixed jaw against a cylinder of `radius` centred on `center`."""
    return Pose(np.asarray(center, float) - axes(quat)[:, 1] * radius, quat)


def interpolate(start: Pose, end: Pose, num_steps: int) -> list[Pose]:
    return [
        Pose((1 - t) * start.pos + t * end.pos, slerp(start.quat, end.quat, t))
        for t in (i / num_steps for i in range(num_steps + 1))
    ]


def rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking `current` to `target`."""
    neg, diff, vel = np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_negQuat(neg, current)
    mujoco.mju_mulQuat(diff, target, neg)
    mujoco.mju_quat2Vel(vel, diff, 1.0)
    return vel


class SO101IK:
    """Position-first IK for the 5-DOF arm: damped least squares on position, orientation in the null space.

    Runs on a robot-only copy of the arm (model/robot/so101.xml with its base placed where the scene mounts
    it), so it never disturbs the simulation and costs a few MB instead of a second full-scene MjData.
    `solve` raises AssertionError when the position misses by more than `pos_tol` or the orientation by more
    than `rot_tol`, as kinematics.IK does.
    """

    def __init__(self, base_pos, base_quat, pos_tol=1e-3, rot_tol=np.deg2rad(5.0)):
        spec = mujoco.MjSpec.from_file(str(MODEL_ROOT / "robot" / "so101.xml"))
        spec.body("base").pos = base_pos
        spec.body("base").quat = base_quat
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        jnt_ids = [self.model.joint(j).id for j in JOINTS]
        self.qpos_adr = [self.model.jnt_qposadr[i] for i in jnt_ids]
        self.dof_adr = [self.model.jnt_dofadr[i] for i in jnt_ids]
        self.site_id = self.model.site("tcp").id
        self.low, self.high = self.model.jnt_range[jnt_ids].T
        self.pos_tol, self.rot_tol = pos_tol, rot_tol
        self.initial_qpos = ARM_READY.copy()
        self.last_rot_error = 0.0

    def _fk(self, qpos):
        self.data.qpos[self.qpos_adr] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.site_id])
        return self.data.site_xpos[self.site_id].copy(), quat

    def solve(self, target_pos: np.ndarray, target_quat: np.ndarray, iters: int = 600) -> np.ndarray:
        qpos = np.clip(np.asarray(self.initial_qpos, float), self.low, self.high)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        cols = self.dof_adr
        for _ in range(iters):
            pos, quat = self._fk(qpos)
            err_p = target_pos - pos
            err_r = rotation_error(target_quat, quat)
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            jp, jr = jacp[:, cols], jacr[:, cols]
            jp_pinv = jp.T @ np.linalg.inv(jp @ jp.T + 1e-6 * np.eye(3))
            null = np.eye(len(cols)) - jp_pinv @ jp
            jr_null = jr @ null
            dq = jp_pinv @ err_p
            dq += null @ (jr_null.T @ np.linalg.solve(jr_null @ jr_null.T + 1e-3 * np.eye(3), err_r - jr @ dq))
            step = np.clip(dq, -0.2, 0.2)
            qpos = np.clip(qpos + step, self.low, self.high)
            if np.linalg.norm(step) < 1e-7:
                break
        pos, quat = self._fk(qpos)
        pos_err = np.linalg.norm(target_pos - pos)
        rot_err = np.linalg.norm(rotation_error(target_quat, quat))
        assert pos_err < self.pos_tol and rot_err < self.rot_tol, \
            f"SO-101 IK miss: {pos_err * 1000:.1f} mm, {np.rad2deg(rot_err):.1f} deg @ {target_pos.tolist()}"
        self.last_rot_error = rot_err
        self.initial_qpos = qpos
        return qpos

    def seed(self, target_pos, target_quat, tries: int = 30, seed: int = 0) -> np.ndarray:
        """Multi-start solve for a path's first waypoint; later waypoints continue from it.

        Picks the solution nearest the current start, so the arm does not swing to a far branch.
        """
        rng = np.random.default_rng(seed)
        start = np.asarray(self.initial_qpos, float).copy()
        best, best_cost = None, np.inf
        for candidate in [start, ARM_READY] + [rng.uniform(self.low, self.high) for _ in range(tries)]:
            self.initial_qpos = candidate
            try:
                solution = self.solve(target_pos, target_quat)
            except AssertionError:
                continue
            cost = np.linalg.norm(solution - start) + 10 * self.last_rot_error
            if cost < best_cost:
                best, best_cost = solution, cost
        if best is None:
            self.initial_qpos = start
            raise AssertionError(f"SO-101 IK: unreachable {np.asarray(target_pos).tolist()}")
        self.initial_qpos = best
        return best


def wrist_rotation_projector(model: mujoco.MjModel, data: mujoco.MjData, prefix: str, site_id: int):
    """A function mapping a goal pose of `site_id` to the nearest orientation a 5-DOF SO-101 can hold there.

    Works on any model with the SO-101's bodies and joints named `prefix` + shoulder, shoulder_lift, gripper:
    the follower in a task scene, or the leader arm (same kinematics up to the wrist) on its own.

    The wrist roll axis must lie in the vertical plane through the pan axis. Given a goal (position, 3x3
    rotation) for the site, the returned rotation turns the goal by the smallest angle that brings the
    roll axis into that plane; roll about the axis and tilt within the plane are kept. Used by teleop,
    which otherwise asks the arm for orientations it cannot reach and trades position away for them.
    """
    mujoco.mj_kinematics(model, data)
    pan_body, gripper_body = model.body(prefix + "shoulder").id, model.body(prefix + "gripper").id
    pan = data.xpos[pan_body][:2].copy()
    # The arm plane is normal to the shoulder-lift axis and sits `lateral` metres to the side of the pan axis
    # (the upper arm is offset from it), so it is found by the pan angle that puts a point at that offset.
    lift = model.joint(prefix + "shoulder_lift").id
    normal0 = data.xaxis[lift].copy()
    normal0[2] = 0.0
    normal0 /= np.linalg.norm(normal0)
    reach0 = data.xpos[gripper_body][:2] - pan
    lateral = float(reach0 @ normal0[:2])
    forward0 = reach0 - lateral * normal0[:2]
    # Which way the arm reaches relative to its plane normal, as a sign on the normal turned +90 degrees.
    side = 1.0 if forward0 @ np.array([-normal0[1], normal0[0]]) >= 0 else -1.0
    site_rot = model.site_quat[site_id]
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, site_rot)
    site_in_gripper = mat.reshape(3, 3)
    axis_in_site = site_in_gripper.T @ np.array([0.0, 0.0, 1.0])
    offset = model.site_pos[site_id].copy()
    offset[2] = 0.0  # from the roll axis to the site, perpendicular to the axis
    offset_in_site = site_in_gripper.T @ offset

    def project(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        for _ in range(3):
            axis = rotation @ axis_in_site
            on_axis = position - rotation @ offset_in_site
            radial = on_axis[:2] - pan
            reach = np.linalg.norm(radial)
            if reach < abs(lateral) + 1e-3:
                break
            # The pan joint turns the plane normal to n = (cos a, sin a) with radial . n = lateral. Of the two
            # solutions, keep the one where the arm reaches toward the point rather than away from it.
            phi = np.arctan2(radial[1], radial[0])
            spread = np.arccos(np.clip(lateral / reach, -1.0, 1.0))
            normal = None
            for alpha in (phi + spread, phi - spread):
                candidate = np.array([np.cos(alpha), np.sin(alpha), 0.0])
                if side * (radial @ np.array([-candidate[1], candidate[0]])) > 0:
                    normal = candidate
            if normal is None:
                break
            along = axis @ normal
            if abs(along) < 1e-6:
                break
            target = axis - along * normal
            norm = np.linalg.norm(target)
            if norm < 1e-6:  # roll axis horizontal and across the plane: no nearest orientation
                break
            target /= norm
            turn = np.cross(axis, target)
            angle = np.arctan2(np.linalg.norm(turn), axis @ target)
            quat, mat = np.zeros(4), np.zeros(9)
            mujoco.mju_axisAngle2Quat(quat, turn / max(np.linalg.norm(turn), 1e-12), angle)
            mujoco.mju_quat2Mat(mat, quat)
            rotation = mat.reshape(3, 3) @ rotation
        return rotation

    return project



class SO101Arm:
    dof = len(JOINTS)
    side = "right"  # the operator's hand that teleoperates it (openteach_bridge reads this)

    def __init__(self, model: mujoco.MjModel, prefix: str = ROBOT_PREFIX):
        self.model = model
        self.prefix = prefix
        self.jnt_ids = [model.joint(prefix + j).id for j in JOINTS]
        self.jnt_span = [int(model.jnt_qposadr[i]) for i in self.jnt_ids]
        self.dof_span = [int(model.jnt_dofadr[i]) for i in self.jnt_ids]
        self.act_span = [model.actuator(prefix + j).id for j in JOINTS]
        self.gripper_id = model.actuator(prefix + "gripper").id
        self.gripper_jnt_adr = model.joint(prefix + "gripper").qposadr.item()
        self.site_id = model.site(prefix + "tcp").id
        # Teleoperation with a leader arm drives the follower about the point where the leader's handle is held.
        self.handle_site_id = model.site(prefix + "handle").id
        self.gripper_body = model.body(prefix + "gripper").id
        self.base_name = prefix + "base"
        self.base_body = model.body(self.base_name).id
        self.pan_body = model.body(prefix + "shoulder").id
        self.jaw_bodies = (model.body(prefix + "gripper").id, model.body(prefix + "moving_jaw_so101_v1").id)
        self.state_indices = list(self.jnt_span) + [self.gripper_jnt_adr]
        self.action_indices = list(self.act_span) + [self.gripper_id]
        self.camera = prefix + "wrist_cam"
        self.ik: SO101IK | None = None

    def register_ik(self, data: mujoco.MjData):
        """Build the IK around the base's world pose (the base is fixed, so this holds for the episode)."""
        mujoco.mj_kinematics(self.model, data)
        self.ik = SO101IK(data.xpos[self.base_body].copy(), data.xquat[self.base_body].copy())

    def pan_xy(self, data: mujoco.MjData) -> np.ndarray:
        return data.xpos[self.pan_body][:2].copy()

    def rotation_projector(self, data: mujoco.MjData, site_id: int):
        """See `wrist_rotation_projector`."""
        return wrist_rotation_projector(self.model, data, self.prefix, site_id)

    def get_site_pose(self, data: mujoco.MjData) -> Pose:
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, data.site_xmat[self.site_id])
        return Pose(data.site_xpos[self.site_id].copy(), quat)

    def qpos_perturb(self) -> np.ndarray:
        """Initial joint perturbation on the scale AutoBio uses for the Aloha arm."""
        return np.random.uniform((-0.2, -0.15, -0.1, -0.1, -0.2), (0.2, 0.15, 0.1, 0.1, 0.2))

    def set_pose(self, data: mujoco.MjData, qpos: np.ndarray, gripper: float = GRIPPER_OPEN):
        data.qpos[self.jnt_span] = qpos
        data.ctrl[self.act_span] = qpos
        data.qpos[self.gripper_jnt_adr] = gripper
        data.ctrl[self.gripper_id] = gripper

    def jaws_touching(self, data: mujoco.MjData, body_id) -> bool:
        """True when both the fixed and the moving jaw touch `body_id` (a body or several), the grasp condition."""
        return len(self.jaws_in_contact(data, body_id)) == 2

    def jaws_in_contact(self, data: mujoco.MjData, body_id) -> set:
        """Which jaw bodies touch `body_id` (one id, or an iterable of ids that count as one object)."""
        targets = {int(body_id)} if np.isscalar(body_id) else {int(b) for b in body_id}
        seen = set()
        for con in data.contact[:data.ncon]:
            b1, b2 = self.model.geom_bodyid[con.geom1], self.model.geom_bodyid[con.geom2]
            if b1 in targets and b2 in self.jaw_bodies:
                seen.add(int(b2))
            elif b2 in targets and b1 in self.jaw_bodies:
                seen.add(int(b1))
        return seen


class SO101Task(Task):
    """AutoBio Task with one SO-101. `cameras` maps observation keys to camera names."""
    ready: np.ndarray = ARM_READY
    cameras = {"image": "rear_cam"}

    def init_robot(self, prefix: str = ROBOT_PREFIX):
        self.arm = SO101Arm(self.model, prefix)

    def reset_robot(self):
        """Reset physics, then put the arm at `ready` with AutoBio's joint perturbation."""
        self.manager.reset()
        low, high = self.model.jnt_range[self.arm.jnt_ids].T
        self.arm.set_pose(self.data, np.clip(self.ready + self.arm.qpos_perturb(), low, high))
        mujoco.mj_kinematics(self.model, self.data)

    def robot_info(self, prompt: str, seed, **extra) -> dict:
        return {
            "prefix": prompt,
            "state_indices": self.arm.state_indices,
            "action_indices": self.arm.action_indices,
            "camera_mapping": dict(self.cameras),
            "seed": seed,
            **extra,
        }


class SO101Expert(Expert):
    """Motion primitives for SO-101 experts."""
    freq = 20
    qc_vel = 1.0
    qc_acc = 1.0
    settle = 0.2

    def init_expert(self):
        self.period = int(round(1.0 / self.dt / self.freq))
        self.arm.register_ik(self.data)

    def sync_ik(self):
        self.arm.ik.initial_qpos = self.data.qpos[self.arm.jnt_span].copy()

    def pose(self) -> Pose:
        return self.arm.get_site_pose(self.data)

    def run_trajectory(self, trajectory):
        steps = int((trajectory.duration + self.settle) / self.dt)
        for step in range(steps):
            if step % self.period == 0:
                self.data.ctrl[self.arm.act_span] = Topp.query(trajectory, step * self.dt)
            self.step_and_log({})

    def path_follow(self, path: list[Pose], speed: tuple[float, float] | None = None):
        qc_vel, qc_acc = speed or (self.qc_vel, self.qc_acc)
        planner = Topp(dof=self.arm.dof, qc_vel=qc_vel, qc_acc=qc_acc, ik=self.arm.ik.solve)
        self.run_trajectory(planner.jnt_traj(path))

    def joint_move(self, qpos: np.ndarray):
        start = self.data.qpos[self.arm.jnt_span].copy()
        path = ta.SplineInterpolator(np.linspace(0, 1, 2), np.stack([start, qpos]))
        vel = ta.constraint.JointVelocityConstraint(np.tile([-self.qc_vel, self.qc_vel], (self.arm.dof, 1)))
        acc = ta.constraint.JointAccelerationConstraint(np.tile([-self.qc_acc, self.qc_acc], (self.arm.dof, 1)))
        self.run_trajectory(ta.algorithm.TOPPRA([vel, acc], path).compute_trajectory(0, 0))
        self.arm.ik.initial_qpos = qpos.copy()

    def gripper_control(self, value: float, delay: int = 200):
        self.data.ctrl[self.arm.gripper_id] = value
        self.wait(delay)

    def wait(self, steps: int):
        for _ in range(steps):
            self.step_and_log({})
