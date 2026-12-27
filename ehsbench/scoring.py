"""EHSBench episode scoring. Only measured state, the seeded layout and task definition are needed."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import geometry as geo, tasks, threads

VERSION = 1
CONTACT_N = .05
GRASP_STEPS = 10
REACH_M = .02
# Stable component names are also used by logs and policy evaluation.
WEIGHTS = {
    "lift": dict(reach=.20, nearby=.10, grasp=.10, lift=.10),
    "pick_place": dict(reach=.10, nearby=.05, grasp=.05, lift=.10, carry=.10, transport=.10),
    "open": dict(reach=.10, nearby=.05, grasp=.05, turn=.20, cap_lift=.10),
}


@dataclass(frozen=True)
class Component:
    key: str
    label: str
    credit: float
    progress: float

    @property
    def earned(self):
        return self.progress * self.credit


@dataclass(frozen=True)
class EpisodeScore:
    """Immutable cumulative snapshot. Only the change in total is a step reward."""
    task: str
    components: tuple[Component, ...]
    success: bool
    finish: str

    @property
    def partial(self) -> float:
        return min(.5, math.fsum(c.earned for c in self.components))

    @property
    def total(self) -> float:
        return 1. if self.success else self.partial

    @property
    def progress(self) -> dict[str, float]:
        return {c.key: c.progress for c in self.components}

    def rows(self):
        return [dict(key=c.key, label=c.label, credit=c.credit, progress=c.progress, earned=c.earned)
                for c in self.components] + [dict(key="success", label=self.finish, credit=1.,
                                                 progress=float(self.success), earned=float(self.success))]

    def as_dict(self):
        return dict(version=VERSION, task=self.task, success=self.success, partial=self.partial,
                    total=self.total, progress=self.progress, earned={c.key: c.earned for c in self.components})


def _closeness(start, now, full):
    if now <= full:
        return 1.
    if start <= full or now >= start:
        return 0.
    return math.log(start / now) / math.log(start / full)


class EpisodeScorer:
    """Construct after settling. Feed one state per control step, including the final pre-reset state."""
    def __init__(self, spec: tasks.TaskSpec | str, layout: tasks.Layout, initial: tasks.SceneState):
        self.spec = tasks.TASKS[spec] if isinstance(spec, str) else spec
        self.layout = layout
        self.opening = self.spec.capability == "open"
        self.target = "cap" if self.opening else "vessel"
        self.vessel = geo.VESSELS[self.spec.vessel]
        self.start = {side: self._distance(initial, arm) for side, arm in initial.arms.items()}
        self.previous = {side: (a.gripper_target, a.gripper) for side, a in initial.arms.items()}
        self.streak = dict.fromkeys(initial.arms, 0)
        self.held = False
        self.turned = 0.
        if self.opening:
            self.yaw = tasks.cap_relative(initial, self.spec.vessel)[2]
        if self.spec.capability == "pick_place":
            self.destination = self._to_goal(layout.vessel_pos)[0]
        target = "cap" if self.opening else ("tube" if self.spec.vessel == "tube_50ml" else "bottle")
        self.labels = dict(reach=f"Reach {target}", nearby="Close nearby", grasp=f"Grasp {target}",
                           lift="Lift 15 cm" if self.spec.capability == "lift" else "Lift clear",
                           carry="Carry and release", transport="Over destination", turn="Unscrew cap",
                           cap_lift="Lift cap")
        self.finish = {"lift": "Lift complete", "pick_place": "Placed and released", "open": "Cap off"}[self.spec.capability]
        self.weights = WEIGHTS[self.spec.capability]
        self.values = dict.fromkeys(self.weights, 0.)
        self.score = self._snapshot(False)

    def _snapshot(self, won):
        rows = tuple(Component(key, self.labels[key], weight, float(self.values[key]))
                     for key, weight in self.weights.items())
        return EpisodeScore(self.spec.id, rows, bool(won), self.finish)

    def _distance(self, state, arm):
        obj = state.objects[self.target]
        x, y, z = obj.rotation.inv().apply(arm.pinch_pos - obj.pos)
        if self.opening:
            radius, low, high = self.vessel.cap_radius, -threads.CAP_H * self.vessel.thread_scale, 0.
        else:
            radius, low, high = self.vessel.body_radius, 0., self.vessel.body_top
        return math.hypot(max(0., math.hypot(x, y) - radius), max(low-z, z-high, 0.))

    def _to_goal(self, pos):
        if self.spec.vessel == "tube_50ml":
            return np.linalg.norm(self.layout.destination_wells() - pos[:2], axis=1).min(), tasks.PLACE_WELL_RADIUS
        square = self.layout.squares["destination"]
        xy = geo.to_table(np.asarray(pos)[None, :2] - square.xy, (0., 0.), -square.yaw)[0]
        return max(abs(xy)), geo.TAPED_SQUARE_HALF - tasks.PLACE_SQUARE_MARGIN

    def update(self, state: tasks.SceneState, *, success: bool | None = None) -> EpisodeScore:
        if self.score.success:
            return self.score
        v = self.values
        held = False
        reaches = []
        for side, arm in state.arms.items():
            old_target, old_gap = self.previous[side]
            self.previous[side] = arm.gripper_target, arm.gripper
            both = bool(min(arm.contacts.get(self.target, (0., 0.))) > CONTACT_N)
            closing = arm.gripper_target < old_target - 1e-6 or arm.gripper_target < arm.gripper - .0005
            if closing or both:
                distance = self._distance(state, arm)
                reaches.append(_closeness(self.start[side], distance, REACH_M))
                stopped = abs(arm.gripper - old_gap) < .0001 and arm.gripper > .0005
                if both or (stopped and distance <= REACH_M):
                    v["nearby"] = 1.
            self.streak[side] = self.streak[side] + 1 if both else 0
            if self.streak[side] >= GRASP_STEPS:
                v["grasp"] = 1.
            held |= both
        if reaches:
            v["reach"] = max(reaches)
        pos = state.objects["vessel"].pos
        height = float(pos[2]) - self.layout.vessel_pos[2]
        if self.opening:
            rise, _, yaw = tasks.cap_relative(state, self.spec.vessel)
            self.turned += math.remainder(yaw - self.yaw, math.tau)
            self.yaw = yaw
            v["turn"] = min(1., max(0., self.turned / (math.tau * geo.RELEASE_TURNS)))
            v["cap_lift"] = max(v["cap_lift"], min(1., rise / tasks.CAP_OFF_RISE))
        elif self.spec.capability == "pick_place":
            clearance = geo.RACK_HEIGHT if self.spec.vessel == "tube_50ml" else .02
            if held and height >= clearance:
                v["lift"] = 1.
            distance, full = self._to_goal(pos)
            if v["lift"] and held and distance <= full:
                v["transport"] = 1.
            if v["lift"] and self.held and not held:
                v["carry"] = _closeness(self.destination, distance, full)
            self.held = held
        else:
            v["lift"] = max(v["lift"], min(1., height / tasks.LIFT_HEIGHT))
        if success is None:
            success = tasks.success(state, self.layout, self.spec)
        self.score = self._snapshot(success)
        return self.score


class ScoreReader:
    """Consume native snapshots. For lightweight environments without them, use the same scorer."""
    def __init__(self, env, initial):
        self._fallback = None
        scorer = getattr(env, "scorer", None)
        if scorer is None:
            self._fallback = scorer = EpisodeScorer(env.spec, env.layout, initial)
        self.score = scorer.score

    def read(self, result):
        last = self.score.total
        if self._fallback is None:
            self.score = result.scoring
            return result.reward
        else:
            self.score = self._fallback.update(result.state, success=result.success)
        return self.score.total - last
