"""The rig EHSBench's VR follower sends the leader: two leader arms that stand and start as Isaac Sim's arms do.

Needs vr-leader-bench (set VRLB to its checkout) and MuJoCo.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

if os.environ.get("VRLB"):
    sys.path.insert(0, os.environ["VRLB"])
pytest.importorskip("vr_leader_bench", reason="set VRLB to a vr-leader-bench checkout")
mujoco = pytest.importorskip("mujoco")

from ehsbench import rig, robot  # noqa: E402
from ehsbench.arena.env import home_action  # noqa: E402
from ehsbench.vr_follower import rig_message, wire_joints  # noqa: E402


def leader_for(message):
    from vr_leader_bench.robots import get_robot
    from vr_leader_bench.ros.leader import LeaderConfig, VirtualLeader, rig_layouts

    return VirtualLeader(LeaderConfig(robot="b601rs"), rig_layouts(message, get_robot("b601rs")))


def follower_links(arm: str, q: np.ndarray) -> dict[str, np.ndarray]:
    """World positions of EHSBench's own arm links (the model Isaac Sim is built from), base at rig.MOUNTS."""
    model = mujoco.MjModel.from_xml_path(str(robot.MJCF))
    data = mujoco.MjData(model)
    root = int(np.flatnonzero(model.body_parentid == 0)[1])
    mount = rig.MOUNTS[arm]
    model.body_pos[root], model.body_quat[root] = mount.base_xyz, mount.base_quat_wxyz
    for name, value in zip(robot.ARM_JOINTS, q):
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_kinematics(model, data)
    return {f"link{k}": data.xpos[model.body(f"link{k}").id].copy() for k in range(1, 7)}


def test_both_arms_on_the_wire_prefixed_one_arm_plain():
    assert wire_joints(("right",)) == robot.ARM_JOINTS + ("gripper",)
    assert wire_joints(tuple(rig.ARMS))[:7] == tuple(f"left_{n}" for n in robot.ARM_JOINTS + ("gripper",))


def test_the_leader_arms_stand_and_start_where_isaacs_do():
    from vr_leader_bench.ros.leader import BASE_HEIGHT

    home = home_action()
    leader = leader_for(rig_message(tuple(rig.ARMS), home))
    # Publishing the leader's start pose commands exactly the pose Isaac starts every episode at: no jump.
    assert leader.joint_command() == pytest.approx(home, abs=1e-9)
    lift = np.array([0.0, 0.0, BASE_HEIGHT])   # the leader's bench top is the follower's z = 0
    for i, arm in enumerate(rig.ARMS):
        expected = follower_links(arm, rig.HOME_Q[arm])
        for link, position in expected.items():
            drawn = leader.data.xpos[leader.model.body(f"{arm}_{link}").id] - lift
            assert drawn == pytest.approx(position, abs=1e-6), (arm, link)


def test_moving_an_arm_in_the_rig_moves_its_leader(monkeypatch):
    monkeypatch.setitem(rig.MOUNTS, "left", rig.ArmMount("left", (0.05, 0.40, 0.0), base_yaw=0.3))
    leader = leader_for(rig_message(tuple(rig.ARMS), home_action()))
    from vr_leader_bench.ros.leader import BASE_HEIGHT

    base = leader.data.xpos[leader.model.body("left_base_link").id]
    assert base == pytest.approx([0.05, 0.40, BASE_HEIGHT])
    expected = follower_links("left", rig.HOME_Q["left"])
    drawn = leader.data.xpos[leader.model.body("left_link6").id] - [0.0, 0.0, BASE_HEIGHT]
    assert drawn == pytest.approx(expected["link6"], abs=1e-6)
