"""Drive a simulated seed-zero tube lift through the same inputs as a headset.

Use the reference joint path to plan the motion of a virtual right hand.
Only send hand position, orientation, grip and thumbstick input. The running
leader solves IK again and the follower runs its ordinary teleoperation loop.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from vr_leader_bench.fake_headset import controller
from vr_leader_bench.robots import get_robot
from vr_leader_bench.ros.leader import LeaderConfig, VirtualLeader, rig_layouts
from vr_leader_bench.vr.controllers import ControllerConfig

from ehsbench import rig, robot
from ehsbench.arena.env import home_action
from ehsbench.vr_follower import rig_message


class LiftGesture:
    duration = 23

    def __init__(self):
        home = home_action()
        layout = rig_layouts(rig_message(("left", "right"), home), get_robot("b601rs"))
        leader = VirtualLeader(LeaderConfig(robot="b601rs"), layout)
        with np.load(Path(__file__).with_name("lift_tube.npz"), allow_pickle=False) as data:
            positions = np.vstack((home, data["actions"]))
        # This model is local to the test client. Sample the tracker site in
        # the leader's frame and express the hand motion relative to pickup.
        arm = leader.arms[1]
        translations, turns = [], []
        for q in positions:
            leader.snap_to(q)
            translations.append(leader.data.site_xpos[arm.site].copy())
            turns.append(leader.data.site_xmat[arm.site].reshape(3, 3).copy())
        self.translation = np.array(translations) - translations[0] + [.2, -.28, .38]
        self.turn = Rotation.from_matrix(np.array(turns) @ turns[0].T).as_rotvec()

        # Open from calibrated rest to the approach gap with the thumbstick.
        # Let the physical racks reach it before squeezing around the tube.
        gap = positions[:, -1]
        self.grasp = int(np.flatnonzero(np.diff(gap) < 0)[0]) + 1
        config = ControllerConfig()
        travel = gap.max() / robot.GRIPPER_OPEN / (4 * config.claw_rate)
        self.partial = -(config.claw_deadzone + travel * (1 - config.claw_deadzone))

    def __call__(self, seconds):
        # Wait for the squeeze anchor, then move slowly enough to accommodate
        # the different input, leader and follower sampling rates.
        tick = np.clip((seconds - 1.2) * rig.CONTROL_HZ / 1.08, 0., len(self.translation) - 1)
        i = min(int(tick), len(self.translation) - 2)

        def sample(values):
            return values[i] + (tick - i) * (values[i + 1] - values[i])

        stick = self.partial if 1.25 <= seconds < 5.25 else float(tick >= self.grasp)
        return {"right": controller(sample(self.translation), Rotation.from_rotvec(sample(self.turn)).as_matrix(),
                                    squeeze=.6 < seconds < 20, stick_y=stick,
                                    stick=20.1 <= seconds < 22)}  # End a failed attempt.


class VisualLift(LiftGesture):
    """Introduce a small tracking error. The page must correct it from video."""

    def __init__(self, bias_mm="3,-4"):
        try:
            x, y = (float(v) for v in bias_mm.split(","))
            if not 4 <= np.hypot(x, y) <= 10:
                raise ValueError
        except ValueError as exc:
            raise ValueError("Use VR_VISUAL_BIAS_MM=x,y with a displacement of 4 to 10 mm") from exc
        # The check requires a visible (>10 px) error, within the range
        # of the local wrist calibration and its bounded corrections.
        self.bias_mm = (x, y)
        super().__init__()

    def __call__(self, seconds):
        sample = super().__call__(seconds)
        fraction = min(1., max(0., (seconds - 4.) / .4))
        for axis, mm in enumerate(self.bias_mm):
            sample["right"]["p"][axis] += fraction * mm / 1000
        return sample


class GripPulses:
    """Virtual hands only. Probe different phases of both control clocks."""

    count = 24
    start = 7.5  # A full 50 mm opening at 8.349 mm/s and a settled baseline.
    # Allow at least three stable wrist exposures even at 8 Hz, while
    # sampling different phases of the control and leader clocks.
    period = 2.019
    pixel_baseline_ms = 500
    end = start + count * period
    duration = int(end) + 4

    def __call__(self, seconds):
        # Anchor first. Reopen fully and leave time to settle before the
        # baseline for the next pulse. Hold the stick button to end the test.
        phase = (seconds - self.start) % self.period if self.start <= seconds < self.end else self.period
        opening = 0.8 <= seconds < 2.0 or .42 <= phase < .89
        stick = 1. if phase < .32 else -1. if opening else 0.
        return {
            side: controller([.16, sign * .30, .27], squeeze=.6 < seconds < self.end, stick_y=stick,
                             stick=side == "right" and self.end + .1 <= seconds < self.end + 2.2)
            for side, sign in (("left", 1), ("right", -1))
        }
