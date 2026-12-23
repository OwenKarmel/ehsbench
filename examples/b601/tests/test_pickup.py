"""CPU checks for both single-arm models and their seeded rack targets."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ehsbench.paths import ASSETS
from examples.b601.pickup.backend import ArenaBackend, load_task_spec, profile_for
from examples.b601.pickup.run import ArmIK, CAP_GRIP_DEPTH, TASKS, TILT_DEG


@pytest.mark.parametrize("robot", TASKS)
def test_finger_mapping_and_seeded_grasps(robot):
    spec = load_task_spec(TASKS[robot])
    profile = profile_for(spec["robot"])
    base = spec["robot"]["base"]
    ik = ArmIK(str(ASSETS / "robots" / robot / f"{robot}.xml"), base["pos"], base["quat_wxyz"])
    backend = ArenaBackend.__new__(ArenaBackend)
    backend.profile = profile
    joints = backend._from_wire([*profile.ready, .035])
    assert joints[6:] == pytest.approx([.035, -.035] if robot == "b601" else [.035] * 3)
    down = ik.fk(profile.ready)[1]
    rotation = Rotation.from_euler("y", -TILT_DEG[robot], degrees=True).as_matrix() @ down
    for seed in range(5):
        row, col = np.random.default_rng(seed).integers(5, size=2)
        target = np.array(spec["rack"]["slots"]["positions"][row][col])
        target += spec["tube"]["cap_in_body_frame"]["pos"]
        target[2] -= CAP_GRIP_DEPTH
        _, error = ik.solve(target, rotation, profile.ready)
        assert error < .002, (seed, row, col)


@pytest.mark.parametrize("task", TASKS.values())
def test_pickup_assets(task, tmp_path):
    usd = pytest.importorskip("pxr.Usd")
    from examples.b601.pickup.arena_assets import task_usds

    for path in task_usds(task, cache=tmp_path).values():
        stage = usd.Stage.Open(str(path))
        assert stage.GetDefaultPrim()
