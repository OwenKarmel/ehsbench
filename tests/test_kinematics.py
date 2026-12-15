"""ehsbench.kinematics against MuJoCo's kinematics on the same B601-RS model (values recorded in tests/data)."""

import json
from pathlib import Path

import numpy as np
import pytest

from ehsbench.kinematics import ArmIK
from ehsbench.robot import READY

REFERENCE = json.loads((Path(__file__).parent / "data" / "b601rs_mujoco_fk.json").read_text())


@pytest.fixture(scope="module")
def ik():
    return ArmIK()


def test_limits_match(ik):
    low, high = REFERENCE["limits"]
    np.testing.assert_allclose(ik.low, low)
    np.testing.assert_allclose(ik.high, high)


def test_down_matches(ik):
    np.testing.assert_allclose(ik.down.ravel(), REFERENCE["down"], atol=1e-9)


@pytest.mark.parametrize("case", REFERENCE["fk"], ids=lambda c: f"q={c['q'][0]:+.2f},{c['q'][1]:+.2f}")
def test_forward_kinematics_matches_mujoco(ik, case):
    pos, rot = ik.fk(case["q"])
    np.testing.assert_allclose(pos, case["pos"], atol=1e-9)
    np.testing.assert_allclose(rot.ravel(), case["rot"], atol=1e-9)


def test_jacobian_matches_finite_differences(ik):
    q = READY + 0.1
    jac = ik.jacobian(q)
    eps = 1e-6
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        (p1, r1), (p0, r0) = ik.fk(q + dq), ik.fk(q - dq)
        np.testing.assert_allclose((p1 - p0) / (2 * eps), jac[:3, i], atol=1e-6)
        omega = r1 @ r0.T   # small rotation over 2 eps
        w = np.array([omega[2, 1] - omega[1, 2], omega[0, 2] - omega[2, 0], omega[1, 0] - omega[0, 1]]) / 2
        np.testing.assert_allclose(w / (2 * eps), jac[3:, i], atol=1e-6)


def test_inverse_kinematics_reaches_what_mujoco_reached(ik):
    for case in REFERENCE["ik"]:
        if not case["reached"]:
            continue
        rot = np.array(case["rot"]).reshape(3, 3)
        q = ik.reach(case["pos"], rot, READY)
        assert q is not None
        pos, got = ik.fk(q)
        assert np.linalg.norm(pos - case["pos"]) < 1.5e-3


def test_batched_jacobian_is_exact_for_arbitrary_joint_angles(ik):
    rng = np.random.default_rng(42)
    for _ in range(20):
        q = rng.uniform(ik.low, ik.high)
        _, hinges, (site, _) = ik._frames(q)
        reference = np.stack([np.concatenate((np.cross(axis, site - origin), axis))
                              for origin, axis in hinges], axis=1)
        np.testing.assert_array_equal(ik.jacobian(q), reference)
        np.testing.assert_array_equal(ik.fk(np.append(q, 0.04))[0], site)
    with pytest.raises(ValueError):
        ik.fk([0.5])


@pytest.mark.parametrize("iterations", [8, 9, 10, 300, 301, 100_001])
def test_repeated_inverse_kinematics_preserves_cycle_phase(monkeypatch, iterations):
    monkeypatch.setenv("EHSBENCH_NATIVE_IK", "0")
    solver = ArmIK()
    calls = []

    def frames(q):
        calls.append(q.copy())
        # The step clamp makes the exact sequence 0, 0.2, 0, 0.2, ...
        x = -1.0 if q[0] == 0 else 1.0
        return {}, [], (np.array([x, 0, 0]), np.eye(3))

    monkeypatch.setattr(solver, "_frames", frames)
    monkeypatch.setattr(solver, "_jacobian", lambda *_: np.eye(6))
    start = READY.copy()
    start[0] = 0
    result, _, _ = solver.solve(np.zeros(3), np.eye(3), start, iters=iterations)
    start[0] = 0.2 if iterations % 2 else 0
    np.testing.assert_array_equal(result, start)
    assert len(calls) <= 11
