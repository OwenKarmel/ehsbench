"""Joint waypoints for a scripted B601 unscrew of the bottle cap, solved by IK on the MuJoCo model.

The gripper points straight down over the cap (end_link +x = world -z) with its pinch point at the cap's mid
height. joint6 turns the gripper about its approach axis; with the gripper pointing down, *decreasing* joint6
turns it anticlockwise seen from above, which unscrews. joint6 spans +-3.14 rad, under one turn, so the script
twists, lets go, turns back and regrasps.

Used by tools/isaac_b601_bottle.py (Isaac Lab); plain MuJoCo + numpy, so it also runs on the CPU alone:

    python tools/b601_bottle_waypoints.py      # prints the waypoints and the IK residuals
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[3]
SCENE = REPO / "assets" / "tasks" / "b601_bottle" / "b601_bottle.xml"
TASK = REPO / "assets" / "tasks" / "b601_bottle" / "task.json"
ARM = [f"joint{i}" for i in range(1, 7)]

GRASP_BELOW_TOP = 0.004   # pinch point below the cap top; lower and the fingertips press on the bottle's shoulder
TWIST_START = 2.9     # joint6 at each grasp; the twist runs it down to TWIST_END
TWIST_END = -2.9


def solve(model, data, target_pos, joint6, seed, iters=300, orientation_weight=1.0, active=(0, 1, 2, 3, 4)):
    """Joints 1-5 placing the pinch site at target_pos with end_link +x pointing down; joint6 given.

    orientation_weight < 1 lets the gripper tilt to reach (for lifting a cap that is already free); ``active``
    lists the joints (0-4) the solver may move, the others keep their seed values.
    """
    q_adr = [model.joint(j).qposadr[0] for j in ARM]
    active = list(active)
    d_adr = [model.joint(ARM[i]).dofadr[0] for i in active]
    lo = model.jnt_range[[model.joint(ARM[i]).id for i in active], 0]
    hi = model.jnt_range[[model.joint(ARM[i]).id for i in active], 1]
    site, body = model.site("pinch").id, model.body("end_link").id
    q = np.array(seed, float)
    q[5] = joint6
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(iters):
        data.qpos[q_adr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        approach = data.xmat[body].reshape(3, 3)[:, 0]
        err = np.concatenate([target_pos - data.site_xpos[site],
                              orientation_weight * np.cross(approach, [0, 0, -1.0])])
        if np.linalg.norm(err[:3]) < 1e-5 and np.linalg.norm(err[3:]) < 1e-4 * orientation_weight + 1e-9:
            break
        mujoco.mj_jacSite(model, data, jp, None, site)
        mujoco.mj_jacBody(model, data, None, jr, body)
        J = np.vstack([jp[:, d_adr], orientation_weight * jr[:, d_adr]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        q[active] = np.clip(q[active] + 0.5 * dq, lo, hi)
    data.qpos[q_adr] = q
    mujoco.mj_kinematics(model, data)
    approach = data.xmat[body].reshape(3, 3)[:, 0]
    return q, float(np.linalg.norm(target_pos - data.site_xpos[site])), float(np.degrees(np.arccos(-approach[2])))


RAISE = 0.12            # the final lift: the pinch point this far above the grasp height
RAISE_JOINT4 = 1.50     # joint4 held just inside its limit (1.57), where a vertical gripper stops at +6 cm


def solve_raise(model, data, target_pos, seed):
    """Lift a free cap higher than a vertical gripper can reach: joint4 held at RAISE_JOINT4, the wrist allowed to
    tilt (about 16 degrees at +12 cm). Returns (q, position error, tilt in degrees)."""
    seed = np.array(seed, float)
    seed[3] = RAISE_JOINT4
    return solve(model, data, target_pos, seed[5], seed, iters=3000, orientation_weight=0.03, active=(0, 1, 2, 4))


def waypoints(bottle_xy=None, height_offset=0.0):
    """[(name, joints[6], gripper (m of finger_left), seconds)], moving linearly in joint space between them.

    height_offset raises every grasp pose (a deliberately failing grasp above the cap); the lift waypoints are
    left out then.
    """
    spec = json.loads(TASK.read_text())
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    x, y = bottle_xy if bottle_xy is not None else spec["bottle"]["pos"][:2]
    table = spec["table"]["top_height"]
    cap_top = table + spec["thread"]["seated_cap_z_in_bottle_frame"]
    grasp_z = cap_top - GRASP_BELOW_TOP   # the fingertips reach 15 mm below the pinch point: the cap's lower edge
    ready = np.array(spec["robot"]["ready"])
    open_, closed = 0.05, 0.0
    out, residuals = [], []

    def at(name, z, j6, grip, seconds, seed, offset=True):
        q, err, tilt = solve(model, data, np.array([x, y, z + (height_offset if offset else 0.0)]), j6, seed)
        residuals.append((name, err, tilt))
        out.append((name, q.tolist(), grip, seconds))
        return q

    out.append(("ready", ready.tolist(), open_, 1.0))
    q = at("above", grasp_z + 0.05, TWIST_START, open_, 2.0, ready, offset=False)
    q = at("down", grasp_z, TWIST_START, open_, 1.5, q)
    out.append(("grip", q.tolist(), closed, 1.0))
    q = at("twist1", grasp_z + 0.0005, TWIST_END, closed, 5.0, q)          # ~0.92 turn anticlockwise
    out.append(("release", q.tolist(), open_, 0.8))
    q = at("back", grasp_z + 0.0035, TWIST_START, open_, 3.0, q)          # the cap has climbed ~3.5 mm
    out.append(("regrip", q.tolist(), closed, 1.0))
    q = at("twist2", grasp_z + 0.0050, TWIST_END, closed, 5.0, q)          # past the 1.29 turn release
    if height_offset:
        return out, residuals
    q = at("lift", grasp_z + 0.05, TWIST_END, closed, 2.5, q)              # straight up, gripper vertical
    q, err, tilt = solve_raise(model, data, np.array([x, y, grasp_z + RAISE]), q)
    residuals.append(("raise", err, tilt))
    out.append(("raise", q.tolist(), closed, 2.5))
    out.append(("hold", q.tolist(), closed, 1.5))
    return out, residuals


if __name__ == "__main__":
    points, residuals = waypoints()
    for name, err, tilt in residuals:
        print(f"{name:8s} IK position error {err * 1e3:.3f} mm, approach {tilt:.3f} deg off vertical")
    for name, q, grip, seconds in points:
        print(f"{name:8s} {seconds:4.1f}s grip {grip:.3f}  " + " ".join(f"{v:+.3f}" for v in q))
