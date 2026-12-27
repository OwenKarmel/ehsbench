"""ehsbench.vr_oracle: MrRobo's EHSBench oracle as the VR follower's scripted demo.

The chunk bookkeeping is tested with a stand-in oracle. With MrRobo and inspect-robots on the path (MRROBO=<checkout>,
plus inspect_robots importable), the real oracle also plays every task to success in the follower's own loop (act,
env.step, act...) on MrRobo's kinematic stand-in for EHSBenchEnv (no physics).
"""

from __future__ import annotations

import os
import sys
import types

import numpy as np
import pytest

from ehsbench import vr_oracle
from ehsbench.tasks import TASKS

if os.environ.get("MRROBO"):
    sys.path.insert(0, os.environ["MRROBO"])
    sys.path.insert(0, os.path.join(os.environ["MRROBO"], "tests"))


class Chunk(types.SimpleNamespace):
    pass


class StubOracle:
    """Two waypoints of two steps, then "done"; records which observations it was asked about."""

    def __init__(self):
        self.seen, self.phase = [], "start"

    def reset(self, scene):
        self.seen, self.calls = [], 0

    def act(self, observation):
        self.seen.append(observation)
        self.calls += 1
        if self.calls > 2:
            return Chunk(actions=(), terminal="done")
        self.phase = f"waypoint {self.calls}"
        return Chunk(actions=tuple(types.SimpleNamespace(data=np.full(12, 10 * self.calls + k)) for k in range(2)),
                     terminal=None)


class StubEmbodiment:
    def __init__(self):
        self.observed = []

    def begin_episode(self, state, instruction):
        return ("first", state)

    def observe(self, state):
        self.observed.append(state)
        return ("obs", state)

    def joint_action(self, data):
        return np.full(14, float(data[0]))


def test_chunks_play_one_action_a_step_and_the_oracle_is_asked_at_each_chunks_end():
    env = types.SimpleNamespace(spec=TASKS["lift_tube"])
    demo = vr_oracle.OracleDemo(env, StubEmbodiment(), StubOracle())
    demo.reset("s0")                                         # plans (the first chunk) during reset
    assert demo.policy.seen == [("first", "s0")] and not demo.done
    played = [demo.act(f"s{k}")[0] for k in range(6)]
    assert played == [10, 11, 20, 21, 21, 21]               # then holds the last action once done
    assert demo.policy.seen[1] == ("obs", "s2")             # asked again after the chunk's last step
    assert demo.done and demo.phase == "done"
    demo.reset("t0")                                         # a new episode starts over
    assert not demo.done and demo.act("t0")[0] == 10


@pytest.fixture(scope="module")
def kinematic():
    try:
        from test_ehsbench_oracle import KinematicEnv
    except ImportError:
        pytest.skip("needs MrRobo's tests (MRROBO=<checkout>) and inspect_robots")
    if not vr_oracle.available():
        pytest.skip("needs MrRobo and inspect_robots on the path")
    return KinematicEnv


@pytest.mark.parametrize("task", sorted(TASKS))
def test_the_oracle_plays_each_task_to_success_in_the_followers_loop(task, kinematic):
    env = kinematic(task)
    state = env.reset(1)
    demo = vr_oracle.make_policy(env)
    demo.reset(state)
    phases = set()
    for _ in range(int(TASKS[task].episode_length_s * 30) + 10):
        action = demo.act(state)
        assert action.shape == (14,) and np.isfinite(action).all()
        phases.add(demo.phase)
        result = env.step(action)
        state = result.state
        if result.success or result.truncated:
            break
    assert result.success, sorted(phases)
    assert len(phases) > 2
