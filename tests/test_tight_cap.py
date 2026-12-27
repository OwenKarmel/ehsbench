"""CPU checks for the two tight opening variants."""
from dataclasses import replace
import math

import pytest

from ehsbench.arena.tight_cap import resistance
from ehsbench.tasks import TASKS, sample_layout


@pytest.mark.parametrize("base", ["open_bottle", "open_tube"])
def test_matched_opening_tasks(base):
    tight = TASKS[base + "_tight"]
    original = TASKS[base]
    assert tight.seal_torque_nm == .35 and original.seal_torque_nm == 0
    assert replace(tight, id=base, instruction=original.instruction, seal_torque_nm=0) == original
    for seed in range(4):
        layout = sample_layout(tight, seed)
        assert replace(layout, task=base) == sample_layout(original, seed)


@pytest.mark.parametrize("degrees, torque", [
    (-2, .35), (0, .35), (1, .32), (2, .25), (3, .15), (4, .10),
    (5, .05), (8, 0), (360, 0), (450, 0),
])
def test_seal_resistance(degrees, torque):
    assert resistance(math.radians(degrees), .35) == pytest.approx(torque)


def test_twist_tracks_reversals_reseating_and_pose_changes():
    from unittest.mock import Mock
    import numpy as np
    from scipy.spatial.transform import Rotation
    from ehsbench.arena.tight_cap import Seal

    brake = Seal.__new__(Seal)
    brake.joint = Mock()
    brake.limit, brake.height, brake.peak = Mock(), .12, .35
    brake.reset()

    def observe(degrees, rise=0):
        # Vary the vessel's pose and the sign of the cap quaternion independently.
        rotation = Rotation.from_euler("zyx", [degrees * 2, 60, 35], degrees=True)
        cap = rotation * Rotation.from_euler("z", degrees, degrees=True)
        pos = rotation.apply([0, 0, brake.height + rise])
        brake.observe(np.r_[np.zeros(3), rotation.as_quat()], np.r_[pos, -cap.as_quat()])
        assert math.degrees(brake.angle) == pytest.approx(degrees, abs=1e-9)
        return brake.torque

    assert observe(0) == .35
    assert observe(2) == pytest.approx(.25)
    for degrees in (10, 160, 260, 360, 400, 240, 100):
        assert observe(degrees) == 0
    brake.joint.SetActive.assert_called_with(False)
    assert observe(3) == pytest.approx(.15)
    brake.joint.SetActive.assert_called_with(True)
    assert observe(0, rise=.006) == 0
    assert observe(0) == pytest.approx(.35)
    brake.reset()
    assert brake.angle == 0 and brake.torque == .35
