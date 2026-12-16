"""Check fresh planner decisions against a recorded EHSBench demo, without starting Isaac Sim.

The input is a full stock control trace saved by arena.benchmark with the
demo's commands. Physics has already run. Each planner call sees the state
before the corresponding action, including the previous gripper targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from .. import rig, vr_oracle
from ..tasks import TASKS, ArmState, BodyState, SceneState, sample_layout
from .env import home_action


def check(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        if not {"task", "seed", "actions", "left.q", "right.q", "vessel.pos"} <= set(data.files):
            raise ValueError(f"{path} requires a full demo trace, including measured joints and object poses")
        # Avoid reading the much larger 240 Hz fields. The policy sees only control observations.
        fields = {k: data[k] for k in data.files if not k.startswith("physics.")}
    task, seed = fields["task"].item(), fields["seed"].item()
    expected = fields["actions"]
    previous = home_action()
    if not len(expected) or expected.shape != (len(expected), len(previous)):
        raise ValueError(f"{path} has missing or malformed demo commands")
    spec = TASKS[task]
    dt = 1. / rig.CONTROL_HZ
    env = SimpleNamespace(spec=spec, layout=sample_layout(spec, seed), control_dt=dt,
                          ik={arm: rig.arm_ik(arm) for arm in rig.ARMS})
    policy = vr_oracle.make_policy(env)
    names = [k.removesuffix(".pos") for k in fields if k.endswith(".pos")]
    costs = []
    elapsed = 0.
    for tick, reference in enumerate(expected):
        arms = {}
        for i, arm in enumerate(rig.ARMS):
            # B601-RS stores joint1 to joint6 followed by the driven jaw and its two mimics.
            q = fields[f"{arm}.q"][tick]
            pos, rot = env.ik[arm].fk(q[:6])
            contacts = {name: tuple(map(float, fields[f"{arm}.{name}.forces"][tick])) for name in ("vessel", "cap")}
            arms[arm] = ArmState(q[:6], float(q[6]), float(previous[7*i+6]), pos, rot, contacts)
        objects = {name: BodyState(*(fields[name + key][tick] for key in (".pos", ".quat", ".v"))) for name in names}
        state = SceneState(elapsed, arms, objects)
        if tick == 0:
            start = time.thread_time()
            policy.reset(state)
            setup = time.thread_time() - start
        start = time.thread_time()
        actual = policy.act(state)
        costs.append(time.thread_time() - start)
        if not np.array_equal(actual, reference) or not np.isfinite(actual).all():
            raise ValueError(f"{task} seed {seed} command {tick + 1} differs from {path}")
        previous = actual.copy()
        elapsed += dt
    return dict(task=task, seed=seed, commands=len(expected), native_ik=all(a._native is not None for a in env.ik.values()),
                planning_cpu_s=setup, decisions_cpu_s=sum(costs), max_cpu_ms=max(costs)*1000,
                slowest_command=int(np.argmax(costs)) + 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    for path in parser.parse_args().traces:
        print("EHSBench policy", json.dumps(check(path)), flush=True)
