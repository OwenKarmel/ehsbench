"""Rest, stop clearance and rack coupling on the actual B601-RS assets."""

import json

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
import trimesh

from ehsbench import rig, robot
from ehsbench.arena.b601rs import shoulder_hulls
from ehsbench.arena.env import home_action
from ehsbench.paths import ASSETS
from ehsbench.vr_oracle import clear_wrist_stop


def test_calibrated_rest_is_closed_and_zero_on_both_arms():
    spec = json.loads((ASSETS / "tasks" / robot.DRIVES_TASK / "task.json").read_text())["robot"]
    assert spec["ready"] == [0.0] * 6
    assert spec["gripper_at_reset"] == robot.GRIPPER_CLOSED == 0
    np.testing.assert_array_equal(home_action(), np.zeros(14))
    for arm in rig.ARMS:
        pose = np.array(rig.HOME_Q[arm])
        clear_wrist_stop(pose)
        np.testing.assert_array_equal(pose, np.zeros(6))


def test_wrist_stop_contact_and_demo_clearance():
    """Intersect convex half spaces in link2 coordinates. No PhysX or FCL installation required."""
    directory = robot.MJCF.parent / "meshes" / "shared"
    upper = trimesh.load_mesh(directory / "link2.STL")
    wrist = trimesh.load_mesh(directory / "link5.STL").convex_hull
    hulls = [ConvexHull(v).equations for v in shoulder_hulls(upper.vertices).values()]
    ik = rig.arm_ik("right")

    def collides(q):
        x2, r2 = ik.body_pose(q, "link2")
        x5, r5 = ik.body_pose(q, "link5")
        cover = ConvexHull((wrist.vertices @ r5.T + x5 - x2) @ r2).equations
        for hull in hulls:
            planes = np.vstack((hull, cover))
            result = linprog(np.zeros(3), planes[:, :3], -planes[:, 3], bounds=(None, None))
            if result.success:
                return True
            assert result.status == 2  # infeasible
        return False

    assert not collides(np.zeros(6))
    for elbow, flex, roll in ((.121, -.446, .005), (.0173, -.0559, -.0392)):
        q = np.array([0., 0., elbow, flex, roll, 0.])
        assert collides(q)
        clear_wrist_stop(q)
        assert not collides(q)
    grasp = np.array([-.8713, .834, .0643, .2461, .0035, .002])
    saved = grasp.copy()
    clear_wrist_stop(grasp)
    np.testing.assert_array_equal(grasp, saved)
    assert not collides(grasp)


def test_probe_checks_measured_stop_and_racks_instead_of_controller_targets():
    from tools.realtime.check_b601rs import check, stop_probe

    actions = stop_probe()
    trace = {"actions": actions}
    for i, arm in enumerate(rig.ARMS):
        cmd = actions[:, 7 * i:7 * i + 7]
        joints = np.column_stack((cmd, cmd[:, -1], cmd[:, -1]))
        # Model a successful press, with the elbow held back by contact.
        joints[100:230, 2] = np.maximum(joints[100:230, 2], .15)
        trace[f"{arm}.q"] = np.vstack((np.zeros(9), joints))
        trace[f"physics.{arm}.joints"] = np.repeat(joints, 8, axis=0)[:, None, :]
    assert check(trace)["right.stop_rad"] == .15
    q = trace["physics.right.joints"]
    q[3, 0, 7] += .002
    with pytest.raises(ValueError, match="rack coupling"):
        check(trace)
    q[3, 0, 7] -= .002
    q[175 * 8, 0, 2] = .12
    with pytest.raises(ValueError, match="missed the wrist stop"):
        check(trace)
    trace["left.q"][0, 6] = robot.GRIPPER_OPEN
    with pytest.raises(ValueError, match="rest"):
        check(trace)
