"""The VR follower's demo mode and spectator view, without Isaac Sim: a stand-in EHSBenchEnv and policy.

Needs vr-leader-bench (for the follower Backend) and MuJoCo (for its scene view): set VRLB to its checkout, or put it on
PYTHONPATH. Skipped otherwise.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

if os.environ.get("VRLB"):
    sys.path.insert(0, os.environ["VRLB"])
pytest.importorskip("vr_leader_bench", reason="set VRLB to a vr-leader-bench checkout")
mujoco = pytest.importorskip("mujoco")

from ehsbench import rig  # noqa: E402
from ehsbench.arena import env as arena_env  # noqa: E402
from ehsbench.tasks import TASKS, ArmState, BodyState, SceneState, sample_layout  # noqa: E402


OBJECTS = arena_env.EHSBenchEnv._objects   # the real env's object list (before any test replaces the class)


class FakeEnv:
    """EHSBenchEnv's interface, no physics: the arms are where they are told, the objects where the layout puts them."""

    built: list[FakeEnv] = []

    def __init__(self, task, *, liquid=None, headless=True, cameras=True, device="cuda:0", app=None):
        self.spec = TASKS[task]
        self.app = app if app is not None else SimpleNamespace(name="isaac app")
        self.control_dt = 1.0 / rig.CONTROL_HZ
        self.home = arena_env.home_action()
        self.ik = {arm: rig.arm_ik(arm) for arm in rig.ARMS}
        self.layout = sample_layout(self.spec, 0)
        self.closed = False
        self.origin = np.zeros(3)
        self.env = SimpleNamespace(close=lambda: setattr(self, "closed", True))
        self.steps = 0
        FakeEnv.built.append(self)

    def _state(self, action) -> SceneState:
        arms = {}
        for i, arm in enumerate(rig.ARMS):
            q = np.asarray(action[7 * i:7 * i + 6], float)
            pos, rot = self.ik[arm].fk(q)
            arms[arm] = ArmState(q, float(action[7 * i + 6]), float(action[7 * i + 6]), pos, rot)
        objects = {name: BodyState(np.array([0.3, 0.0, 0.01 * k]), np.array([0.0, 0.0, 0.0, 1.0]))
                   for k, name in enumerate(OBJECTS(self))}
        return SceneState(self.steps * self.control_dt, arms, objects)

    def reset(self, seed):
        self.layout = sample_layout(self.spec, seed)
        self.steps = 0
        return self._state(self.home)

    def step(self, action):
        self.steps += 1
        return arena_env.StepResult(self._state(action), success=self.steps >= 5, terminated=self.steps >= 5,
                                    truncated=False)

    def images(self, cameras=()):
        return {}


class ScriptedStandIn:
    def __init__(self, env):
        self.env, self.t, self.resets = env, 0, 0

    def reset(self, state):
        self.resets += 1
        self.t = 0

    def act(self, state):
        self.t += 1
        action = self.env.home.copy()
        action[0] += 0.01 * self.t   # the left arm's joint1 turns
        return action

    @property
    def done(self):
        return self.t >= 3

    @property
    def phase(self):
        return f"step {self.t}"


def make_policy(env):
    return ScriptedStandIn(env)


@pytest.fixture
def backend(monkeypatch):
    from ehsbench import vr_follower

    monkeypatch.setattr(arena_env, "EHSBenchEnv", FakeEnv)
    FakeEnv.built.clear()
    return vr_follower.make_backend_class()("lift_tube", "right", cameras=(), policy=f"{__name__}:make_policy")


@pytest.mark.parametrize("task", ["open_tube", "open_bottle"])
@pytest.mark.parametrize("mode", ["teleop", "demo"])
def test_unscrewing_tracks_the_cap_relative_to_the_vessel(backend, monkeypatch, task, mode):
    from scipy.spatial.transform import Rotation

    from ehsbench import geometry

    backend.select_task(task)
    assert backend.time_limit == 240.0
    # Start with a small settling offset. Spin and tilt the entire assembly while the cap
    # turns past the yaw wrap, reverses briefly, then continues beyond a full turn.
    fractions = (0, 0, -.05, .25, .55, .35, .65, .95, 1.1)

    def state(i):
        pose = backend.env._state(backend.env.home)
        vessel = Rotation.from_euler("zy", [i * .6, .4])
        yaw = .08 + fractions[i] * 2 * np.pi * geometry.RELEASE_TURNS
        pose.objects["vessel"].quat = vessel.as_quat()
        height = geometry.VESSELS[backend.spec.vessel].seated_cap_z + geometry.threads.PITCH * yaw / (2 * np.pi)
        pose.objects["cap"].pos = pose.objects["vessel"].pos + vessel.apply([0, 0, height])
        pose.objects["cap"].quat = (vessel * Rotation.from_euler("z", yaw)).as_quat()
        return pose

    steps = iter(range(1, len(fractions)))

    def step(action):
        return arena_env.StepResult(state(next(steps)), success=False, terminated=False, truncated=False)

    monkeypatch.setattr(backend.env, "reset", lambda seed: state(0))
    monkeypatch.setattr(backend.env, "step", step)
    backend.reset(0)
    assert backend.metrics() == {"unscrewed": 0.0}
    if mode == "demo":
        backend.start_demo()
    for fraction in fractions[1:]:
        if mode == "demo":
            backend.demo_step()
        else:
            backend.step(backend.joint_targets())
        assert backend.metrics()["unscrewed"] == pytest.approx(np.clip(fraction, 0, 1))
    assert not backend.check()  # Reaching 100% doesn't finish the task until the cap is lifted off.

    backend.reset(1)
    assert backend.metrics() == {"unscrewed": 0.0}
    backend.select_task("lift_tube")
    assert backend.metrics() == {}
    backend.reset(2)
    assert backend.metrics() == {} and backend.time_limit == 60.0


def test_the_demo_plays_the_policy_on_both_arms(backend):
    assert backend.has_demo
    backend.reset(3)
    backend.start_demo()
    for _ in range(3):
        backend.demo_step()
    assert backend.policy.resets == 1 and backend.demo_done()
    assert backend._state.arms["left"].q[0] == pytest.approx(rig.HOME_Q["left"][0] + 0.03)
    assert "Scripted policy: step 3" in backend.hint()
    for _ in range(3):
        backend.demo_step()
    assert backend.check()   # the stand-in env succeeds on its fifth step
    backend.reset(4)
    assert "Scripted policy" not in " ".join(backend.hint())   # teleop again: no policy on the board


def test_a_policy_that_will_not_load_is_reported_not_fatal(monkeypatch):
    from ehsbench import vr_follower

    monkeypatch.setattr(arena_env, "EHSBenchEnv", FakeEnv)
    missing = vr_follower.make_backend_class()("lift_tube", "right", cameras=(), policy="no_such_module:make_policy")
    assert not missing.has_demo
    broken = vr_follower.make_backend_class()("lift_tube", "right", cameras=(), policy=f"{__name__}:no_such_factory")
    broken.reset(0)
    broken.start_demo()
    assert broken.demo_done() and "Scripted policy failed:" in broken.hint()


def test_switching_task_rebuilds_the_scene_in_the_same_app(backend):
    first = FakeEnv.built[-1]
    backend.reset(0)
    backend.start_demo()
    backend.select_task("open_bottle")
    second = FakeEnv.built[-1]
    assert first.closed and second.app is first.app and second.spec.id == "open_bottle"
    assert backend.task == "open_bottle" and backend.policy is None   # a new policy for the new env
    assert backend.time_limit == TASKS["open_bottle"].episode_length_s
    assert [task for task, _ in backend.tasks] == list(TASKS)


class FakeStage:
    """isaac_scene.StageExport without Isaac Sim: one body per object, the task in the payload."""

    def __init__(self, env, label=None, camera=None):
        self.env, self.label, self.camera = env, label, camera
        self.bodies = ["left_arm/link1", "vessel"]
        self.geoms, self.triangles = [{"body": "vessel"}], 12

    def payload(self):
        from vr_leader_bench.vr import stage

        box = (np.eye(3, dtype=np.float32), np.array([[0, 1, 2]], np.uint32))
        return stage.pack(self.env.spec.id, self.label, self.bodies, [box],
                          [{"body": "vessel", "mesh": 0, "pos": [0, 0, 0], "quat": [1, 0, 0, 0], "rgba": [1, 1, 1, 1]}],
                          self.camera)

    def poses(self):
        return {name: [0.1 * k, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] for k, name in enumerate(self.bodies)}


def test_the_follower_sends_isaacs_own_scene_and_poses_its_bodies(backend, monkeypatch):
    from vr_leader_bench.vr import stage

    from ehsbench import isaac_scene

    monkeypatch.setattr(isaac_scene, "StageExport", FakeStage)
    assert backend.scene_state() is None                     # nothing to pose before the scene is sent
    payload = backend.scene()
    assert stage.task_of(payload) == "lift_tube"
    header, _ = stage.unpack(payload)
    assert header["camera"]["pos"] != header["camera"]["target"]
    assert backend.scene_state() == {"bodies": FakeStage(None).poses()}
    backend.select_task("open_tube")                         # a new stage: sent again before it is posed
    assert backend.scene_state() is None
    assert stage.task_of(backend.scene()) == "open_tube"
