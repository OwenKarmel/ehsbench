"""The simulator-independent side of the Arena environments (ehsbench.arena.episode, the catalog)."""

import numpy as np
import pytest

from ehsbench import rig
from ehsbench.arena import episode
from ehsbench.tasks import TASKS, sample_layout


def test_layout_seed_counts_episodes_from_the_run_seed():
    assert episode.layout_seed(3, 0) == 3
    assert episode.layout_seed(3, 2) == 5
    assert episode.layout_seed(None, 1) == 1


@pytest.mark.parametrize("task", sorted(TASKS))
def test_every_scene_object_has_a_start_pose(task):
    spec = TASKS[task]
    poses = episode.layout_poses(spec, sample_layout(spec, 7))
    assert set(episode.scene_objects(spec)) <= set(poses)
    for pos, quat in poses.values():
        assert len(pos) == 3 and np.isclose(np.linalg.norm(quat), 1.0)


def test_home_action_is_both_arms_at_home_with_grippers_open():
    home = episode.home_action()
    assert home.shape == (episode.ACTION_SIZE,)
    for arm in rig.ARMS:
        np.testing.assert_allclose(home[episode.arm_slice(arm)][:6], rig.HOME_Q[arm])
        assert home[episode.arm_slice(arm)][6] == pytest.approx(0.05)


def test_settling_is_a_whole_number_of_control_steps():
    assert episode.SETTLE_STEPS == round(episode.SETTLE_S * episode.CONTROL_HZ)
    assert episode.DECIMATION * episode.PHYSICS_DT * episode.CONTROL_HZ == pytest.approx(1.0)


def test_catalog_lists_one_policy_runner_command_per_task():
    from ehsbench.arena import catalog

    commands = {task: catalog.policy_runner_command(task, seed=4) for task in TASKS}
    for task, command in commands.items():
        assert command[-2:] == ["--env_spec", str(episode.task_yaml(task))]
        assert "--seed" in command and command[command.index("--seed") + 1] == "4"


@pytest.mark.parametrize("task", sorted(TASKS))
def test_every_task_yaml_names_its_scene_objects(task):
    import yaml

    data = yaml.safe_load(episode.task_yaml(task).read_text())
    ids = {obj["id"] for obj in data["objects"]}
    assert set(episode.scene_objects(TASKS[task])) <= ids
    (subtask,) = data["task"]["subtasks"]
    assert subtask["kind"] == "EHSBenchTask" and subtask["params"] == {"vessel": "vessel", "cap": "cap"}
    assert all(obj["params"]["task"] == task for obj in data["objects"])
