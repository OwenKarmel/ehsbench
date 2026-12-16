"""Compare the optional forward and inverse kinematics with the NumPy path, including failures."""

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import scipy

from ehsbench import rig
from ehsbench._native_ik import for_arm


@pytest.fixture(scope="module")
def helper(tmp_path_factory):
    if (np.__version__, scipy.__version__) != ("2.3.1", "1.17.0") or not shutil.which("g++"):
        pytest.skip("Requires the pinned Arena Python wheels and g++")
    output = tmp_path_factory.mktemp("native-ik")
    source = Path(__file__).resolve().parents[1] / "tools/realtime/ik.cpp"
    subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-ffp-contract=off",
                    source, "-o", output / "libehsik.so"], check=True)
    return output


def test_missing_native_ik_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv("EHSBENCH_REALTIME", str(tmp_path))
    assert rig.arm_ik("right")._native is None


@pytest.mark.parametrize("side", rig.ARMS)
def test_ik_matches_numpy_for_reachable_and_unreachable_poses(side, helper, monkeypatch):
    monkeypatch.setenv("EHSBENCH_REALTIME", str(helper))
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "1")
    fast = rig.arm_ik(side)
    assert fast._native is not None
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "0")
    slow = rig.arm_ik(side)
    assert slow._native is None
    rng = np.random.default_rng(1187)
    for i in range(60):
        q = rng.uniform(slow.low, slow.high)
        pos, rot = slow.fk(q)
        start = q + rng.normal(0.0, 0.02 if i % 2 else 0.5, size=6)
        if i % 4 == 0:
            start *= 1e-4
        if i % 15 == 0:
            pos[0] += 2.
        iters = 300 if i % 15 == 0 else 15
        expected = slow.solve(pos, rot, start, iters=iters)
        result = fast.solve(pos, rot, start, iters=iters)
        for got, ref in zip(result, expected):
            np.testing.assert_array_equal(got, ref)
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "1")
    fast._centered = False
    assert for_arm(fast) is None


@pytest.mark.parametrize("side", rig.ARMS)
def test_native_fk_matches_chain_for_joint_buffers(side, helper, monkeypatch):
    monkeypatch.setenv("EHSBENCH_REALTIME", str(helper))
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "1")
    fast = rig.arm_ik(side)
    assert fast._native is not None
    rng = np.random.default_rng(12345)
    angles = [np.zeros(6), fast.low, fast.high, [1e-3, -1e-3, 1e-5, -1e-5, 0., -0.]]
    angles.extend(rng.uniform(-3., 3., (512, 9)))
    angles.extend(rng.uniform(-3., 3., (256, 18)).astype(np.float32)[:, ::2])
    for q in angles:
        expected = fast._frames(q)[2]
        for actual, reference in zip(fast.fk(q), expected):
            np.testing.assert_array_equal(actual, reference)
    with pytest.raises(ValueError, match="joint coordinates"):
        fast.fk([0.] * 5)


def test_native_grasp_rotation_cache_is_private_and_checks_reference(helper, monkeypatch):
    monkeypatch.setenv("EHSBENCH_REALTIME", str(helper))
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "1")
    arm = rig.arm_ik("right")
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "0")
    baseline = rig.arm_ik("right")
    for yaw, tilt, twist in [(.32, .7, -.1), (np.float64(.32), .7, -.1), (.1, .9, .37), (.1, -.0, .0)]:
        expected = baseline.grasp_rotation(yaw, tilt, twist)
        first = arm.grasp_rotation(yaw, tilt, twist)
        np.testing.assert_array_equal(first, expected)
        first[:] = np.nan
        np.testing.assert_array_equal(arm.grasp_rotation(yaw, tilt, twist), expected)
    for model in (arm, baseline):
        model.down = model.down.T.copy()
    np.testing.assert_array_equal(arm.grasp_rotation(.1, -.0), baseline.grasp_rotation(.1, -.0))


def test_native_joint_stop_and_cycle_phase(helper, monkeypatch):
    monkeypatch.setenv("EHSBENCH_REALTIME", str(helper))
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "1")
    fast = rig.arm_ik("left")
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "0")
    baseline = rig.arm_ik("left")
    rng = np.random.default_rng(1988)
    for n in (8, 9, 16, 17, 80, 300, 301, 511, 512):
        pos = rng.uniform(-1, 1, 3)
        rot = fast.grasp_rotation(*rng.normal(size=3))
        q = rng.uniform(fast.low, fast.high)
        expected = baseline.solve(pos, rot, q, n)
        for actual, reference in zip(fast.solve(pos, rot, q, n), expected):
            np.testing.assert_array_equal(actual, reference)


def test_native_error_angle_keeps_scipy_projection_and_reflection_checks(helper, monkeypatch):
    monkeypatch.setenv("EHSBENCH_REALTIME", str(helper))
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "1")
    fast = rig.arm_ik("left")
    assert fast._native is not None
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "0")
    slow = rig.arm_ik("left")
    q = np.asarray(rig.HOME_Q["left"], dtype=float)[:6]
    pos, rot = slow.fk(q)
    for error in (0., 1e-15, 1e-10, 0.04):
        target = rot.copy()
        target[:, 0] += error * target[:, 1]
        for actual, expected in zip(fast.solve(pos, target, q, 1), slow.solve(pos, target, q, 1)):
            np.testing.assert_array_equal(actual, expected)
    reflected = rot @ np.diag([1., 1., -1.])
    for solver in (slow, fast):
        with pytest.raises(ValueError, match="determinant"):
            solver.solve(pos, reflected, q, 1)
