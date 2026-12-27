"""Generate simulation-only stress commands from the calibrated B601-RS scene.

Use a stock --audit-contacts opening trace to perturb an observed turn.
The solver comparison must independently verify the resulting contact coverage.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


def _smooth(tick, knots, levels):
    t = np.interp(tick, knots, np.arange(len(knots)))
    i = np.minimum(t.astype(int), len(knots) - 2)
    u = t - i
    x = np.array(levels)
    return x[i] + (x[i + 1] - x[i]) * (u * u * (3 - 2 * u))


def forearm_press():
    """Touch links 4 and 5 in two separate passes with both hands turned away."""
    tick = np.arange(446)
    arm = np.zeros((len(tick), 7))
    # Turn both wrists outward before bringing the arms together. Separate
    # them again while raising the wrists for the second pass.
    reach = _smooth(tick, [0, 90, 350, 440], [0, 1, 1, 0])
    raise_wrists = _smooth(tick, [155, 245, 350, 440], [0, 1, 1, 0])
    arm[:, 1:5] = (reach[:, None] * [1.8, 1.35, -.5, 1.]
                   + raise_wrists[:, None] * [.27, .25, 1.92, 0.])
    arm[:, 0] = _smooth(tick, [0, 90, 118, 140, 176, 245, 287, 315, 350, 440],
                        [0, .53, .688, .688, .35, .35, .642, .642, .35, 0])
    right = arm.copy()
    right[:, [0, 4]] *= -1
    return np.column_stack([arm, right])


def finger_press():
    """Face the two open grippers together, press both pairs of fingertips, then withdraw."""
    tick = np.arange(281)
    arm = np.zeros((len(tick), 7))
    # The wrists approach at the same height. Counterrotate joint 5 so
    # the pinch axes stay parallel as the shoulders turn inward. After
    # contact the shoulders stall near .283 rad. Continuing to rotate
    # the wrists with the targets would peel one fingertip pair away.
    reach = _smooth(tick, [0, 79, 196, 275], [0, 1, 1, 0])
    arm[:, 1:4] = reach[:, None] * [1.59388429, 1.11313959, .48072308]
    arm[:, 0] = _smooth(tick, [0, 79, 120, 152, 196, 275], [0, .185, .315, .315, .185, 0])
    arm[:, 4] = np.minimum(arm[:, 0], .283) - reach * np.pi / 2
    arm[:, 6] = _smooth(tick, [0, 101, 174, 275], [0, .018, .018, 0])
    right = arm.copy()
    right[:, [0, 4]] *= -1
    return np.column_stack([arm, right])


def rapid_fingers():
    """Reverse the aperture targets while the motors are still slewing."""
    tick = np.arange(391)
    # Approach along the pinch frame's X axis. Keep the tips parallel
    # as the shoulders rotate. The inner gripper stays narrow on entry.
    reach = _smooth(tick, [0, 79, 306, 385], [0, 1, 1, 0])
    angle = _smooth(tick, [0, 79, 116, 145, 155, 170, 183, 209, 239, 261, 273, 283, 293, 306, 385],
                    [0, .185, .312, .312, .3, .312, .312, .185, .312, .312, .3, .312, .312, .185, 0])
    left = np.zeros((len(tick), 7))
    left[:, 1:4] = reach[:, None] * [1.59388429, 1.11313959, .48072308]
    left[:, 0] = angle
    left[:, 4] = angle - reach * np.pi / 2
    right = left.copy()
    right[:, [0, 4]] *= -1
    # The second approach starts before the aperture reversal
    # completes. The environment rate-limits both commands.
    times = [0, 85, 119, 136, 171, 182, 203, 217, 241, 256, 282, 293, 314, 385]
    left[:, 6] = _smooth(tick, times, [0, .033, .033, .007, .007, .033, .033,
                                      .003, .003, .009, .009, .003, .003, 0])
    right[:, 6] = _smooth(tick, times, [0, .003, .003, .009, .009, .003, .003,
                                       .033, .033, .007, .007, .033, .033, 0])
    return np.column_stack([left, right])


def nested_fingers():
    """Nest the grippers, squeeze, withdraw under load, then exchange roles."""
    tick = np.arange(801)
    left = np.zeros((len(tick), 7))
    reach = _smooth(tick, [0, 128, 645, 778], [0, 1, 1, 0])
    angle = _smooth(tick, [0, 128, 178, 284, 322, 432, 482, 588, 626, 645, 778],
                    [0, .185, .312, .312, .185, .185, .312, .312, .185, .185, 0])
    left[:, 0] = angle
    left[:, 1:4] = reach[:, None] * [1.59388429, 1.11313959, .48072308]
    left[:, 4] = angle - reach * np.pi / 2
    right = left.copy()
    right[:, [0, 4]] *= -1
    # Allow time for a full jaw exchange before the second approach.
    # Mirror the first pinch 304 commands later, within the motor slew.
    times = [0, 178, 188, 268, 322, 482, 492, 572, 626, 778]
    left[:, 6] = _smooth(tick, times, [0, .031, .031, .0165, .0165, .003, .003, .008, .008, 0])
    right[:, 6] = _smooth(tick, times, [0, .003, .003, .008, .008, .031, .031, .0165, .0165, 0])
    return np.column_stack([left, right])


def press():
    """Approach, press, retract and repeat with offset open jaws, then return home."""
    tick = np.arange(361)
    arm = np.zeros((len(tick), 7))
    arm[:, 1:4] = _smooth(tick, [0, 75, 280, 355], [0, 1, 1, 0])[:, None] * [1.8, 1.6, -.45]
    arm[:, 0] = _smooth(tick, [75, 119, 145, 182, 218, 242, 280], [0, .615, .615, .25, .59, .59, 0])
    arm[:, 6] = _smooth(tick, [149, 209, 256, 316], [0, .010, .010, 0])
    right = arm.copy()
    right[:, 0] *= -1
    right[:, 5] = _smooth(tick, [180, 213, 244, 275], [0, .45, .45, 0])
    return np.column_stack([arm, right])


@dataclass(frozen=True)
class _Pinch:
    """First stroke geometry in metres and degrees, relative to the rack or table."""

    seed: int
    height: float
    cap: float
    yaw: float
    slant: float
    roll: float = 0.
    offset: float = 0.
    swing: float = 94.
    raised: bool = False


@dataclass(frozen=True)
class _Regrip:
    """Approach the cap again after releasing the turning hand."""

    count: int
    level: float
    yaw: float
    slant: float
    swing: float = 96.
    clearance: float = .010
    drop: float = 0.
    release: float = 0.


_TUBE_GRIP = (
    _Pinch(0, 0.091, 0.111, 2.0, 50.0),
    _Regrip(5, 0.0, 2.0, 50.0, drop=0.008, release=0.018),
)
_TUBE_RIM_GRIP = (
    _Pinch(0, 0.094, 0.111, 2.0, 50.0, roll=2.0, offset=0.002, swing=88.0),
    _Regrip(6, 0.0, 2.0, 50.0, drop=0.011, release=0.018),
)
_PINCHES = {
    "open_tube": _TUBE_GRIP,
    "open_tube_tight": _TUBE_GRIP,
    "open_bottle": (
        _Pinch(25, 0.097, 0.115, 0.0, 54.0, offset=0.003),
        _Regrip(6, 0.004, 0.0, 54.0),
    ),
    "open_bottle_tight": (
        _Pinch(3, 0.0965, 0.1145, 0.0, 50.0, roll=8.0, offset=0.003, swing=88.0, raised=True),
        _Regrip(6, 0.004, 0.0, 54.0),
    ),
}


def _ramp(t, start, end):
    u = min(1., max(0., (t - start) / (end - start)))
    return u * u * (3 - 2 * u)


def _rotation(axis, degrees):
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


def _target(arm, pos, rot, previous):
    x, pos_error, angle_error = arm.solve(pos, rot, previous)
    if (not np.isfinite(x).all() or not np.isfinite([pos_error, angle_error]).all()
            or pos_error > .0005 or angle_error > .008):
        raise ValueError("Unreachable pinch target")
    return x


def _first_stroke(left, right, vessel, cap, hold, grip):
    # Stay on the calibrated elbow branches. Approach with the left
    # hand first and let it close before the right hand descends.
    left_seed = np.array([.374, 2.098, .566, 1.532, -1.232, 0.])
    right_seed = np.array([-1.073, 1.782, 1.705, -1.087, -.585, -.909])
    start = _rotation("z", grip.yaw) @ _rotation("y", grip.slant)
    delay = 60 if grip.raised else 0
    approach = cap + [0., 0., .005 if grip.raised else 0.]
    first = _target(left, vessel - hold[:, 0] * .057 + [0., 0., .105], hold, left_seed)
    second = _target(right, approach - start[:, 0] * .063 + [0., 0., .026], start, right_seed)
    for t in range(580 + delay):
        if t <= 132:
            q0 = first * _ramp(t, 0, 132)
        elif t <= 268:
            pos = vessel - hold[:, 0] * (.057 * (1 - _ramp(t, 165, 268)))
            pos[2] += .105 * (1 - _ramp(t, 138, 231))
            q0 = _target(left, pos, hold, q0)
        opening0 = .026 * (_ramp(t, 0, 60) - _ramp(t, 275, 318))

        if t <= 205:
            q1 = second * _ramp(t, 85, 205)
        elif t <= 400:
            w = 1. - _ramp(t, 300, 400)
            pos = approach - start[:, 0] * w * .063 + [0., 0., .026 * w]
            q1 = _target(right, pos, start, q1)
        elif grip.raised and t <= 460:
            # Settle onto the rim with the pads already partly closed.
            pos = cap + [0., 0., .005 * (1 - _ramp(t, 425, 460))]
            q1 = _target(right, pos, start, q1)
        elif t >= 456 + delay:
            turn = _ramp(t - delay, 456, 566)
            rot = _rotation("z", grip.swing * turn) @ start
            q1 = _target(right, cap + [0., 0., .001 * turn], rot, q1)
        if grip.raised:
            opening1 = .024 * _ramp(t, 95, 180) - .0055 * _ramp(t, 392, 425) - .0185 * _ramp(t, 466, 504)
        else:
            opening1 = .024 * (_ramp(t, 95, 180) - _ramp(t, 406, 445))
        yield [*q0, opening0, *q1, max(0., opening1)]


def _next_strokes(left, right, vessel, cap, hold, grip, repeat, previous):
    q0, q1 = np.array(previous[:6]), np.array(previous[7:13])
    # Follow the thread as the cap turns, reopening the right hand and
    # lifting clear of the rim before returning for the next stroke.
    rise = .00115
    start = cap + [0., 0., .001]
    yaw, slant = grip.yaw + grip.swing, grip.slant
    for stroke in range(repeat.count):
        target = cap + [0., 0., repeat.level + (stroke + 1) * rise]
        for t in range(1, 271):
            opening0 = 0.
            if stroke == 0 and repeat.drop:
                if 36 < t <= 132:
                    lowered = vessel - [0., 0., repeat.drop * _ramp(t, 36, 132)]
                    q0 = _target(left, lowered, hold, q0)
                opening0 = repeat.release * (_ramp(t, 28, 46) - _ramp(t, 110, 145))

            reset, turn = _ramp(t, 35, 120), _ramp(t, 157, 264)
            angle = yaw + (repeat.yaw - yaw) * reset + repeat.swing * turn
            rot = _rotation("z", angle) @ _rotation("y", slant + (repeat.slant - slant) * reset)
            lift = repeat.clearance * (_ramp(t, 20, 49) - _ramp(t, 103, 132)) + rise * turn
            pos = start * (1 - reset) + target * reset + [0., 0., lift]
            opening1 = .024 * (_ramp(t, 0, 20) - _ramp(t, 132, 152))
            if t > 20:
                q1 = _target(right, pos, rot, q1)
            yield [*q0, opening0, *q1, opening1]
        start = target + [0., 0., rise]
        yaw, slant = repeat.yaw + repeat.swing, repeat.slant

    # Lift with the jaws closed. Success still comes from the environment.
    rot = _rotation("z", yaw) @ _rotation("y", slant)
    for t in range(1, 101):
        pos = target + [0., 0., rise + .045 * _ramp(t, 5, 90)]
        q1 = _target(right, pos, rot, q1)
        yield [*q0, 0., *q1, 0.]


def pinch_opening(task, *, regrip=False, higher_grip=False, rim_grip=False):
    """Generate simulated targets for a direct finger collision during opening.

    The first stroke tests the grip. Optional regrasp strokes continue the
    motion. Read the contact trace and task outcome to check what happened.
    """
    from ehsbench.rig import arm_ik
    from ehsbench.tasks import sample_layout

    if task not in _PINCHES:
        raise ValueError(f"No pinch motion for {task}")
    grip, repeat = _PINCHES[task]
    if rim_grip:
        if task != "open_tube_tight" or higher_grip:
            raise ValueError("The rim grip needs a tight tube without a second height adjustment")
        grip, repeat = _TUBE_RIM_GRIP
    if higher_grip:
        if not task.startswith("open_tube"):
            raise ValueError("The higher grip is calibrated for tubes")
        # Begin 1 mm higher. Return to the same absolute holding height
        # as the standard motion after the first stroke.
        grip = replace(grip, height=.092)
        repeat = replace(repeat, drop=.009)
    left, right = arm_ik("left"), arm_ik("right")
    # Both checkouts use the same placement for a given vessel and seed.
    layout = sample_layout(task.removesuffix("_tight"), grip.seed)
    center = np.array([*layout.vessel_pos[:2], 0.])
    hold = _rotation("z", -92.) @ _rotation("y", grip.roll)
    vessel = center + hold[:, 0] * grip.offset + [0., 0., grip.height]
    cap = center + [0., 0., grip.cap]
    args = left, right, vessel, cap, hold, grip
    rows = list(_first_stroke(*args))
    if regrip:
        rows.extend(_next_strokes(*args, repeat, rows[-1]))
    actions = np.asarray(rows)
    if not np.isfinite(actions).all() or np.max(np.abs(np.diff(actions, axis=0))) > .1:
        raise ValueError("Discontinuous pinch motion")
    return actions, grip.seed


def turn_window(trace):
    """Find the earliest sustained loaded turn, excluding the free cap."""
    from ehsbench.arena.contact_audit import relative_motion

    yaw, height = relative_motion(trace["physics.vessel.transform"], trace["physics.cap.transform"])
    size = len(trace["actions"])
    if len(yaw) != 8 * size:
        raise ValueError("Need eight physics samples per command")
    delta = np.diff(yaw[7::8], prepend=yaw[0])

    def loaded(side, item):
        return trace[f"{side}.{item}.forces"][1:].max(axis=-1) > .5

    held = ((loaded("left", "cap") & loaded("right", "vessel")) |
            (loaded("right", "cap") & loaded("left", "vessel")))
    valid = held & (np.abs(height[7::8] - height[0]) < .0055) & (delta > .002)
    # Allow short stick-slip pauses.
    ticks = np.flatnonzero(valid)
    for group in np.split(ticks, np.flatnonzero(np.diff(ticks) > 4) + 1):
        if len(group) >= 12 and delta[group].sum() > .08:
            return int(group[0]), int(group[-1])
    raise ValueError("No sustained two-handed opening stroke")


def crowd(trace, radians):
    """Steer the backs of the hands together about their moving pinch sites."""
    from scipy.spatial.transform import Rotation
    from ehsbench.rig import arm_ik

    start, stop = turn_window(trace)
    t0 = max(0, start - 8)
    t1 = min(len(trace["actions"]) - 1, stop + 12)
    actions = trace["actions"][:t1 + 20].copy()
    arms = [arm_ik("left"), arm_ik("right")]
    for tick in range(t0, t1 + 1):
        weight = np.sin(np.pi * (tick - t0) / (t1 - t0)) ** 2
        if weight < 1e-8:
            continue
        joints = [actions[tick, offset:offset + 6] for offset in (0, 7)]
        poses = [arm.fk(q) for arm, q in zip(arms, joints)]
        wrists = [pos - .15 * rot[:, 0] for pos, rot in poses]
        for i, (q, arm, (pos, rot)) in enumerate(zip(joints, arms, poses)):
            axis = np.cross(-rot[:, 0], wrists[1-i] - wrists[i])
            if np.linalg.norm(axis) < 1e-8:
                continue
            axis /= np.linalg.norm(axis)
            for factor in (1, .75, .5, .25):
                target = Rotation.from_rotvec(axis * radians * weight * factor).as_matrix() @ rot
                candidate, perr, aerr = arm.solve(pos, target, q)
                if perr < .001 and aerr < .015 and np.max(np.abs(candidate - q)) < .65:
                    q[:] = candidate
                    break
    if np.array_equal(actions, trace["actions"][:len(actions)]):
        raise ValueError("No reachable wrist perturbation")
    return actions


def tilt_vessel_hand(actions, center, radius, radians, *, holder="right"):
    """Tilt the vessel hand around its closing axis, keeping the pinch center fixed.

    The seed-zero bottle policy holds the vessel on the right. Raising its
    elbow brings link4 into the path of the turning left palm. For
    the opposite grasp, tilt the left hand at the same local axis.
    """
    from scipy.spatial.transform import Rotation
    from ehsbench.rig import arm_ik

    result = np.asarray(actions, dtype=float).copy()
    if (result.ndim != 2 or result.shape[1] != 14 or not np.isfinite(result).all()
            or radius < 2 or center < radius or center + radius >= len(result)):
        raise ValueError("Need a complete window of finite bimanual commands")
    if holder not in ("left", "right"):
        raise ValueError("Expected the left or right vessel hand")
    arm = arm_ik(holder)
    offset = 7 if holder == "right" else 0
    for i in range(center - radius + 1, center + radius):
        q = result[i, offset:offset + 6]
        pos, rot = arm.fk(q)
        weight = np.cos((i - center) * np.pi / (2 * radius)) ** 2
        target = rot @ Rotation.from_euler("y", radians * weight).as_matrix()
        candidate, perr, aerr = arm.solve(pos, target, q)
        if perr > .001 or aerr > .015 or np.max(np.abs(candidate - q)) > .65:
            raise ValueError(f"Unreachable {holder}-hand tilt at command {i}")
        q[:] = candidate
    return result


def approach_cap(actions, degrees, *, catch_rim=False):
    """Change the azimuth at which the left hand takes the seed-zero bottle cap.

    The usual reach keeps the two hands apart until the cap has already
    turned. Shift the approach before grasping, then follow the recorded
    pinch center and initial stroke. Keeping the old descent direction
    deliberately catches the cap rim. Stop this probe before the wrist limit.
    """
    from scipy.spatial.transform import Rotation
    from ehsbench.rig import arm_ik

    begin, end, seated = 490, 655, 680
    result = np.asarray(actions, dtype=float).copy()
    if (result.ndim != 2 or result.shape[1] != 14 or not np.isfinite(result).all()
            or len(result) <= seated or not np.isfinite(degrees)):
        raise ValueError("Expected a complete reach and finite bimanual commands")
    arm = arm_ik("left")
    center, _ = arm.fk(result[seated, :6])
    previous = result[begin - 1, :6]
    for i in range(begin, len(result)):
        phase = min((i - begin) / (end - begin), 1.)
        weight = phase * phase * (3 - 2 * phase)
        q = result[i, :6]
        pos, rot = arm.fk(q)
        yaw = Rotation.from_euler("z", degrees * weight, degrees=True).as_matrix()
        # The descent is oblique. Rotate the path around the seated
        # pinch as well, so a jaw does not catch on top of the cap.
        if not catch_rim:
            u = np.clip((i - 540) / 50, 0., 1.)
            pos = pos + u * u * (3 - 2 * u) * (yaw @ (pos - center) - (pos - center))
        candidate, perr, aerr = arm.solve(pos, yaw @ rot, previous)
        if perr > .001 or aerr > .015 or np.max(np.abs(candidate - previous)) > .1:
            raise ValueError(f"Unreachable left-hand approach at command {i}")
        q[:] = candidate
        previous = q
    return result


def regrip_cap(prefix, opening):
    """Release after a short turn, return with open jaws and finish the seed-zero opening."""
    from scipy.spatial.transform import Rotation
    from ehsbench.rig import arm_ik

    # Command 665 is the open, seated pose immediately before the original
    # grasp. The first hand must be free and the vessel hand must stay put.
    reset, steps = 665, 100
    prefix = np.asarray(prefix, dtype=float)
    opening = np.asarray(opening, dtype=float)
    if any(a.ndim != 2 or a.shape[1] != 14 or len(a) <= reset or not np.isfinite(a).all()
           for a in (prefix, opening)):
        raise ValueError("Expected finite bimanual commands including the seated grasp")
    start, target = prefix[-1], opening[reset]
    if start[6] >= target[6] or not np.array_equal(start[7:], target[7:]):
        raise ValueError("End the prefix with the cap held and the vessel hand back in place")
    # Let the first stroke settle before opening. Retain the recorded
    # gripper targets, including the original closing sequence on return.
    pause = np.repeat(start[None, :], 48, axis=0)
    pause[12:, 6] = target[6]
    shift = np.repeat(target[None, :], steps, axis=0)
    arm = arm_ik("left")
    previous = start[:6]
    p0, r0 = arm.fk(previous)
    p1, r1 = arm.fk(target[:6])
    path = Rotation.from_matrix(r1 @ r0.T).as_rotvec()
    for i, row in enumerate(shift):
        u = (i + 1) / steps
        weight = u * u * (3 - 2 * u)
        pos = (1 - weight) * p0 + weight * p1
        rot = Rotation.from_rotvec(weight * path).as_matrix() @ r0
        q, perr, aerr = arm.solve(pos, rot, previous)
        if perr > .001 or aerr > .015 or np.max(np.abs(q - previous)) > .1:
            raise ValueError(f"Unreachable cap regrasp at return command {i}")
        row[:6] = q
        previous = q
    if np.max(np.abs(previous - target[:6])) > .02:
        raise ValueError("Regrasp did not return to the original wrist configuration")
    return np.concatenate([prefix, pause, shift, opening[reset:]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--opening", type=Path)
    source.add_argument("--forearms", action="store_true", help="press links 4 then 5 with the hands apart")
    source.add_argument("--fingers", action="store_true", help="press two opposing pairs of fingertips")
    source.add_argument("--rapid", action="store_true", help="reverse aperture commands during motor slew")
    source.add_argument("--nested", action="store_true", help="exchange inner and outer grippers under load")
    source.add_argument("--tube-pinch", action="store_true", help="turn the racked tube cap with opposing jaws touching")
    source.add_argument("--neck-pinch", action="store_true", help="grasp the bottle neck next to the turning hand")
    height = parser.add_mutually_exclusive_group()
    height.add_argument("--rim-grip", action="store_true", help="pinch the tube rim while breaking the tight seal")
    height.add_argument("--higher-grip", action="store_true", help="start a tube pinch 1 mm higher")
    parser.add_argument("--seed", type=int, help="reset seed for a direct press (default 0)")
    parser.add_argument("--degrees", type=float, default=12.)
    parser.add_argument("--tilt-at", type=int, help="center a vessel-hand tilt on this zero-based bottle command")
    parser.add_argument("--holder", choices=("left", "right"), help="vessel hand for --tilt-at (default right)")
    parser.add_argument("--radius", type=int, default=55, help="half the tilt duration in control ticks")
    parser.add_argument("--tight", action="store_true", help="use the tight seal task for a bottle tilt or pinch")
    parser.add_argument("--limit", type=int, help="keep the first N commands after perturbing the full trajectory")
    parser.add_argument("--approach-yaw", type=float, help="degrees of left-hand rotation for a seal breakaway probe")
    parser.add_argument("--catch-rim", action="store_true", help="keep the oblique descent to stress a jammed grip")
    parser.add_argument("--regrip", action="store_true", help="add opening strokes to a pinch or an approach prefix")
    args = parser.parse_args()
    pinch = args.tube_pinch or args.neck_pinch
    if pinch and args.seed is not None:
        parser.error("The pinch motions each use a calibrated reset seed")
    if args.rim_grip and not (args.tube_pinch and args.tight):
        parser.error("--rim-grip requires --tube-pinch and --tight")
    if args.higher_grip and not args.tube_pinch:
        parser.error("--higher-grip requires --tube-pinch")
    if args.opening and args.seed is not None:
        parser.error("--opening uses the seed from its trace")
    if args.tilt_at is not None and not args.opening:
        parser.error("--tilt-at requires --opening")
    if args.holder and args.tilt_at is None:
        parser.error("--holder requires --tilt-at")
    if args.holder == "left" and args.approach_yaw is not None:
        parser.error("--approach-yaw expects the right hand on the vessel")
    if args.tight and args.tilt_at is None and not pinch:
        parser.error("--tight requires a bottle tilt or pinch")
    if args.approach_yaw is not None and (not args.tight or args.limit is None or pinch):
        parser.error("--approach-yaw needs a --tight bottle tilt and a --limit before the wrist stop")
    if args.catch_rim and args.approach_yaw is None:
        parser.error("--catch-rim requires --approach-yaw")
    if args.regrip and args.approach_yaw is None and not pinch:
        parser.error("--regrip requires --approach-yaw or a pinch")
    if args.opening:
        if not 0 < args.degrees <= 35:
            parser.error("Use an angle in (0, 35] degrees")
        with np.load(args.opening, allow_pickle=False) as trace:
            task, seed = trace["task"].item(), trace["seed"].item()
            if not task.startswith("open_"):
                parser.error("Expected an opening task")
            if args.tilt_at is not None:
                if task != "open_bottle":
                    parser.error("The vessel-hand tilt is for open_bottle")
                opening = trace["actions"]
                actions = tilt_vessel_hand(opening, args.tilt_at, args.radius, np.deg2rad(args.degrees),
                                            holder=args.holder or "right")
                if args.tight:
                    task = "open_bottle_tight"
            else:
                actions = crowd(trace, np.deg2rad(args.degrees))
    elif pinch:
        task = "open_tube" if args.tube_pinch else "open_bottle"
        if args.tight:
            task += "_tight"
        actions, seed = pinch_opening(task, regrip=args.regrip, higher_grip=args.higher_grip,
                                      rim_grip=args.rim_grip)
    elif args.nested or args.rapid:
        motion = nested_fingers if args.nested else rapid_fingers
        actions, task, seed = motion(), "open_bottle_tight", args.seed or 0
    else:
        motion = forearm_press if args.forearms else finger_press if args.fingers else press
        actions, task, seed = motion(), "lift_tube", args.seed or 0
    if args.limit is not None:
        if not 1 <= args.limit <= len(actions):
            parser.error(f"--limit must be between 1 and {len(actions)}")
        actions = actions[:args.limit]
    if args.approach_yaw is not None:
        if seed != 0:
            parser.error("The breakaway approach is calibrated for seed zero")
        actions = approach_cap(actions, args.approach_yaw, catch_rim=args.catch_rim)
        if args.regrip:
            actions = regrip_cap(actions, opening)
    with args.out.open("xb") as out:
        np.savez_compressed(out, actions=actions, task=task, seed=seed)


if __name__ == "__main__":
    main()
