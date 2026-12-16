"""The offline policy check uses observations from before the action, including the last gripper target."""

from types import SimpleNamespace

import numpy as np
import pytest

from ehsbench import rig, vr_oracle
from ehsbench.arena.check_policy import check
from ehsbench.arena.env import home_action


def test_policy_check_replays_pre_action_observations(monkeypatch, tmp_path):
    path = tmp_path / "trace.npz"
    first = home_action()
    first[6] = .013
    second = home_action()
    second[13] = .024
    data = dict(task="lift_tube", seed=0, actions=np.stack([first, second]))
    for arm in rig.ARMS:
        data[f"{arm}.q"] = np.zeros((3, 9), np.float32)
        for obj in ("vessel", "cap"):
            data[f"{arm}.{obj}.forces"] = np.zeros((3, 2))
    data["vessel.pos"] = np.arange(9).reshape(3, 3)
    data["vessel.quat"] = np.tile([0, 0, 0, 1], (3, 1))
    data["vessel.v"] = np.zeros((3, 3))

    def decide(state):
        previous = state.arms["left"].gripper_target
        if state.t == 0:
            assert previous == home_action()[6] and state.objects["vessel"].pos[0] == 0
            return first
        assert previous == first[6] and state.objects["vessel"].pos[0] == 3
        return second

    monkeypatch.setattr(vr_oracle, "make_policy", lambda env: SimpleNamespace(reset=lambda state: None, act=decide))
    np.savez(path, **data)
    assert check(path)["commands"] == 2
    data["actions"][1, 1] += 1e-12
    np.savez(path, **data)
    with pytest.raises(ValueError, match="command 2 differs"):
        check(path)


def test_policy_check_needs_measurements(tmp_path):
    path = tmp_path / "commands.npz"
    np.savez(path, task="lift_tube", seed=0, actions=np.array([home_action()]))
    with pytest.raises(ValueError, match="full demo trace"):
        check(path)
