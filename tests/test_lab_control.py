from types import SimpleNamespace

import pytest

from ehsbench.arena.control import _can_capture, prefill


@pytest.mark.parametrize("envs,left,expected", [(1, 0, [5]), (1, 2, []), (2, 0, [])])
def test_prefill_empty_pool_keeps_all_draws_for_next_reset(envs, left, expected):
    fills = []
    pool = SimpleNamespace(num_envs=envs, remaining=left, pool_size=5, _solve_and_store=fills.append)
    assert prefill(pool) == sum(expected)
    assert fills == expected
    assert prefill(None) == 0


def test_only_known_pose_controllers_are_eligible():
    def fake(name, module):
        return type(name, (), {"__module__": module})()

    assert not _can_capture(SimpleNamespace())
    term = fake("DifferentialInverseKinematicsAction", "isaaclab.envs.mdp.actions.task_space_actions")
    term._ik_controller = fake("DifferentialIKController", "isaaclab.controllers.differential_ik")
    cfg = SimpleNamespace(command_type="pose", ik_method="dls", ik_params={"lambda_val": 0.01},
                          joint_limit_avoidance_gain=0.0)
    term._ik_controller.cfg = cfg
    term._joint_ids = term._jacobi_joint_ids = [0, 1]
    term.device = "cuda:0"
    term.num_envs = 1
    assert _can_capture(term)
    for obj, field, value in ((cfg, "command_type", "position"), (cfg, "ik_method", "pinv"),
                               (cfg, "ik_params", {"lambda_val": 0}), (cfg, "joint_limit_avoidance_gain", 0.05),
                               (term, "num_envs", 4), (term, "device", "cpu"), (term, "_joint_ids", slice(None))):
        original = getattr(obj, field)
        setattr(obj, field, value)
        assert not _can_capture(term)
        setattr(obj, field, original)
