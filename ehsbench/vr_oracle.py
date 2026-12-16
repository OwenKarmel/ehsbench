"""MrRobo's EHSBench oracle as the VR follower's scripted demo (``ehsbench.vr_follower --policy``, the default).

The oracle (``mrrobo.embodiments.ehsbench_oracle``) is an inspect-robots policy: it reads an observation built by
MrRobo's EHSBench embodiment (the arms' 12-D Cartesian state, and with ``privileged=True`` a snapshot of the vessel,
cap, racks and destinations in ``observation.extra["privileged"]``) and returns chunks of 12-D actions, one waypoint
each, the last chunk ``terminal`` ("done"). The follower keeps stepping its EHSBenchEnv itself, so this wraps the
embodiment around that env (``EHSBenchEmbodiment(task, env=env, privileged=True, cameras=False)``) and turns the
oracle into the follower's policy contract: ``reset(state)``, ``act(state)`` -> EHSBenchEnv's 14 joint targets (the
embodiment's IK layer), ``done``, ``phase``.

Needs MrRobo and inspect-robots on the path (``available()`` says whether they are).
"""

from __future__ import annotations

import importlib.util

import numpy as np

from . import robot

ORACLE = "mrrobo.embodiments.ehsbench_oracle"


def clear_wrist_stop(q: np.ndarray) -> None:
    """Unfold the elbow on scripted approaches that would drive the wrist into the shoulder.

    Check intermediate positions as well as the planner's destination.
    Teleoperation can press the physical stop directly.
    """
    q[2] = max(q[2], robot.minimum_elbow(q[3], q[4]))


def available() -> bool:
    try:
        return all(importlib.util.find_spec(name) is not None for name in (ORACLE, "inspect_robots"))
    except (ImportError, ValueError):
        return False


class OracleDemo:
    """The oracle on the follower's env; see the module docstring."""

    def __init__(self, env, embodiment=None, policy=None):
        if embodiment is None or policy is None:
            from mrrobo.embodiments.ehsbench import EHSBenchEmbodiment
            from mrrobo.embodiments.ehsbench_oracle import ehsbench_oracle_policy

            embodiment = embodiment or EHSBenchEmbodiment(env.spec.id, env=env, privileged=True, cameras=False)
            policy = policy or ehsbench_oracle_policy(scene=env.spec.id)
        self.env, self.embodiment, self.policy = env, embodiment, policy
        self.done = False
        self._terminal = False   # the oracle's last chunk said "done": play its actions, then stop asking
        self._actions: list = []
        self._last: np.ndarray | None = None
        self._observation = None

    @property
    def phase(self) -> str:
        return "done" if self.done else str(getattr(self.policy, "phase", ""))

    def reset(self, state) -> None:
        """A new episode (the env was just reset to ``state``). Plans it now: the oracle plans on its first act
        (0.1-6 s), and the follower shows "Planning..." while reset runs."""
        self.policy.reset(None)
        self.done = self._terminal = False
        self._last = None
        self._observation = self.embodiment.begin_episode(state, self.env.spec.instruction)
        self._actions = []
        self._next_chunk()

    def _next_chunk(self) -> None:
        chunk = self.policy.act(self._observation)
        self._actions = list(chunk.actions)
        self._terminal = getattr(chunk, "terminal", None) is not None
        self.done = self._terminal and not self._actions

    def act(self, state) -> np.ndarray:
        """The joint targets for this step. ``state`` is the result of the last step (the first call after reset
        has the reset state, already observed)."""
        if self._last is not None:
            self._observation = self.embodiment.observe(state)
            if not self._actions:
                if self._terminal:
                    self.done = True
                else:
                    self._next_chunk()   # the chunk's last step done: the oracle checks progress here and goes on
        if not self._actions:
            if self._last is None:   # done before moving: hold where the arms are
                self._last = np.concatenate([np.r_[state.arms[arm].q, state.arms[arm].gripper_target]
                                             for arm in ("left", "right")]).astype(float)
            return self._last
        action = self._actions.pop(0)
        self._last = np.array(self.embodiment.joint_action(action.data), float, copy=True)
        for arm in (self._last[:6], self._last[7:13]):
            clear_wrist_stop(arm)
        return self._last


def make_policy(env) -> OracleDemo:
    """The follower's policy factory (``--policy ehsbench.vr_oracle:make_policy``)."""
    return OracleDemo(env)
