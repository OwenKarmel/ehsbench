"""EHSBench's motion tools carried out by the B601-RS in Isaac Lab (session.Executor).

Each skill is a short sequence of gripper poses solved with IK (ehsbench.kinematics) and driven through the PhysX
simulation at 30 Hz, re-aimed from the sensed poses of the vessel and cap as it goes (the robot's perception is
taken as given: the skills know where things are; the agent decides what to do with them). The Monitor runs on
every control step, so scoring sees what physically happened, whatever the skill meant to do: a cap that slips,
a tube lifted by its cap, a tilt past the spill angle.

Grasps:
  * caps: vertical, fingers across the cap, at mid-height. Twisting turns the wrist up to ~150 degrees per grip
    (the B601-RS's joint limits), then lets go and regrips.
  * the tube's body: approach leaned 35 degrees towards +x, so the straight fingers clear the cap (3.5 mm wider
    than the body each side) above the grip, just above the rack's top. The bottle's body: vertical.
  * the gripper keeps its orientation while carrying.
"""

from __future__ import annotations

import io
import math
import os
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .. import geometry as geo
from ..catalog import CONTAINERS
from ..episodes import Episode
from ..kinematics import ArmIK
from ..robot import READY
from ..labels import BANDS
from ..monitor import Monitor
from ..session import CAMERAS, GRASPS, SkillResult, scene_objects
from .sim import EHSBenchSim

threads = geo.threads
JOINT_SPEED = 0.8          # rad/s, the fastest joint on joint-space moves
LINE_SPEED = 0.06          # m/s on straight-line moves
CAP_GRIP = {"tube_50ml": 0.0098, "bottle_200ml": 0.006}
"""How far below the cap's top face the pinch point goes. The pads reach ~15 mm past the pinch point: on the
bottle that low they would close on its shoulder (wider than the cap, just under it), not the cap."""
FINGER_CLEARANCE = 0.005   # open this much wider than the object, per finger (the RS gripper is slow: 8 mm/s)
GRIP = {"tube_50ml": {"z": 0.065, "tilt": math.radians(35.0)},
        "bottle_200ml": {"z": 0.055, "tilt": math.radians(25.0)}}   # on the straight body, below the shoulder
TWIST_LIMIT = 85.0         # the widest wrist twist tried at a cap (degrees); _twist_range narrows it by IK
LIFT = 0.05
TRANSIT_CLEARANCE = {"tube_50ml": 0.062,      # carry the vessel with its bottom this far above the bench: over
                     "bottle_200ml": 0.03}    # the racks' tops (49 mm); the bottle has nothing in its way
CARRY_TILT = math.radians(20.0)
PRESS = 0.003              # while twisting a cap, aim this far below where it is gripped
HOLDER_GRIP_RAISE = 0.007  # a tube in the holder is gripped this much higher (the holder's top is 5 cm up)
POUR_TILT, POUR_YAW = 50.0, 45.0   # the pouring grip: hand leaned 50 degrees, approaching 45 degrees to one side
POUR_ABOVE = 0.05          # the mouth this far above the receiving container's rim
POUR_MAX_DEG = 110.0       # the steepest the arm can tip a held vessel over the beaker (IK search)
REGRIP_CLEARANCE = 0.009   # open this much wider than the cap between twists, so the fingers do not drag it back


TRACE = os.environ.get("EHSBENCH_TRACE")             # print progress once a simulated second
TRACE_FRAMES = os.environ.get("EHSBENCH_TRACE_FRAMES")   # ... and save both camera images every 2 s here


class SkillFailure(Exception):
    """The skill could not be carried out (unreachable, nothing grasped); the message goes to the agent."""


def _jpeg(rgb: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


class ArenaExecutor:
    """One process, one scene: every episode it runs must share the scene key of the first."""

    def __init__(self, episode: Episode, headless: bool = True, sim: EHSBenchSim | None = None,
                 frame_callback=None):
        self.sim = sim or EHSBenchSim(episode.vessel, headless=headless)
        self.ik = ArmIK()
        self.frame_callback = frame_callback   # f(executor) after every control step (videos)
        self.episode = episode

    # --- session.Executor ---------------------------------------------------------------------------------------

    def reset(self, episode: Episode) -> None:
        assert episode.vessel.scene_key == self.sim.vessel.scene_key, "one scene per executor"
        self.episode = episode
        self.vessel = episode.vessel
        self.container = episode.vessel.container
        self.g = geo.VESSELS[self.container]
        self.sim.reset()
        self.monitor = Monitor(self.vessel, self.sim.snapshot())
        self.q = np.array(READY)
        self.grip = 0.05
        self.holding: str | None = None   # "body" or "cap": the vessel is held
        self._trace_next = 0.0   # restart the progress trace with the episode
        self._trace_wall, self._trace_sim, self._frame_next = time.time(), 0.0, 0.0
        self.picked_from = np.array(geo.vessel_start(self.container, self.vessel.stand))
        self.pour_grip = False
        self.cap_held = False

    def run(self, tool: str, args: dict) -> SkillResult:
        self.phase = tool
        names = scene_objects(self.episode)
        noun = CONTAINERS[self.container].noun
        try:
            if tool == "look":
                camera = args.get("camera")
                if camera not in CAMERAS:
                    raise ValueError(f"camera must be one of {CAMERAS}")
                return SkillResult(True, f"The {camera} camera.", self.images([camera]))
            if tool == "examine":
                target = args.get("object")
                if target not in names["objects"] + names["locations"]:
                    raise KeyError(f"no object called {target!r}; objects: {', '.join(names['objects'])}")
                return self.examine(target)
            if tool == "place":
                location = args.get("location")
                if location not in names["locations"]:
                    raise KeyError(f"no location called {location!r}; locations: {', '.join(names['locations'])}")
                return self.place(location)
            if tool == "pour":
                into = args.get("into")
                if into not in names["objects"] + names["locations"]:
                    raise KeyError(f"no object called {into!r}")
                return self.pour(into)
            target = args.get("object")
            if target != noun:
                raise KeyError(f"{target!r} is not something you can do that to; the container is {noun!r}")
            if tool == "pick":
                grasp = args.get("grasp")
                if grasp not in GRASPS:
                    raise ValueError(f"grasp must be one of {GRASPS}")
                return self.pick(grasp)
            if tool == "rotate":
                return self.rotate(float(args.get("degrees", 0.0)))
            if tool == "unscrew_cap":
                return self.unscrew_cap()
            if tool == "screw_on_cap":
                return self.screw_on_cap()
            if tool in ("check_cap", "tighten_cap"):
                return self.tighten_cap(check=tool == "check_cap")
            raise ValueError(f"unknown tool {tool!r}")
        except SkillFailure as failure:
            self._recover()
            return SkillResult(False, f"error: {failure}", self.images(["scene"]))

    def wait(self, seconds: float) -> None:
        for _ in range(max(1, int(round(seconds / self.sim.control_dt)))):
            self._step(self.q, self.grip)

    def sim_time(self) -> float:
        return self.sim.t

    def events(self) -> dict:
        return dict(self.monitor.events)

    def close(self) -> None:
        self.sim.close()

    # --- images ---------------------------------------------------------------------------------------------------

    def images(self, cameras) -> dict[str, bytes]:
        rendered = self.sim.render_images()
        snapshot = self.sim.snapshot()
        out = {}
        for name in cameras:
            self.monitor.saw_label(snapshot, self.sim.camera_view(name))
            out[name] = _jpeg(rendered[name])
        return out

    # --- motion primitives -------------------------------------------------------------------------------------------

    def _step(self, q, grip) -> None:
        self.sim.step(q, grip)
        snapshot = self.sim.snapshot()
        self.monitor.update(snapshot)
        if TRACE:
            self._trace(snapshot)
        if self.frame_callback is not None:
            self.frame_callback(self)

    def _trace(self, snapshot) -> None:
        now = time.time()
        if not hasattr(self, "_trace_next"):
            self._trace_next, self._trace_wall, self._trace_sim, self._frame_next = 0.0, now, self.sim.t, 0.0
        if self.sim.t < self._trace_next:
            return
        rate = (self.sim.t - self._trace_sim) / max(now - self._trace_wall, 1e-6)
        self._trace_next, self._trace_wall, self._trace_sim = self.sim.t + 1.0, now, self.sim.t
        cap = ""
        if snapshot.cap_pos is not None:
            rise, radial, _ = self.monitor.cap_relative(snapshot)
            cap = f" cap rise {rise * 1000:.1f} mm off-axis {radial * 1000:.1f} mm turned {self.monitor.cap_turn_deg():.0f} deg"
        vessel_yaw = math.degrees(Rotation.from_quat(snapshot.vessel_quat).as_euler("xyz")[2])
        print(f"[trace] t={self.sim.t:6.1f}s x{rate:.2f} real time | {getattr(self, 'phase', '')} | grip "
              f"{self.sim.gripper_applied * 1000:.1f} mm fingers {snapshot.finger_on_vessel:.1f}/"
              f"{snapshot.finger_on_cap:.1f} N | vessel z {snapshot.vessel_pos[2]:.4f} yaw {vessel_yaw:.1f} "
              f"tilt {Monitor.tilt_deg(snapshot.vessel_quat):.1f}{cap}", flush=True)
        if TRACE_FRAMES and self.sim.t >= self._frame_next:
            from PIL import Image

            self._frame_next = self.sim.t + 2.0
            directory = Path(TRACE_FRAMES)
            directory.mkdir(parents=True, exist_ok=True)
            for name, rgb in self.sim.render_images().items():
                Image.fromarray(rgb).save(directory / f"{self.sim.t:07.2f}_{name}.jpg")

    def _joints(self, goal, grip=None, speed=JOINT_SPEED, hold_s=0.0) -> None:
        grip = self.grip if grip is None else grip
        start = self.q.copy()
        goal = np.asarray(goal, float)
        steps = max(1, int(math.ceil(np.abs(goal - start).max() / (speed * self.sim.control_dt))))
        for i in range(1, steps + 1):
            self._step(start + (goal - start) * i / steps, grip)
        self.q, self.grip = goal, grip
        for _ in range(int(hold_s / self.sim.control_dt)):
            self._step(self.q, self.grip)

    def _solve(self, pos, rot, what: str) -> np.ndarray:
        q = self.ik.reach(pos, rot, self.q)
        if q is None:
            raise SkillFailure(f"the arm cannot reach {what}")
        return q

    def _pose(self, pos, rot, what: str, grip=None, speed=JOINT_SPEED, hold_s=0.0) -> None:
        self._joints(self._solve(pos, rot, what), grip, speed, hold_s)

    def _line(self, start, end, rot, what: str, grip=None, speed=LINE_SPEED) -> None:
        """Straight line of the pinch point, orientation fixed, IK chained along it."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        n = max(1, int(math.ceil(np.linalg.norm(end - start) / 0.005)))
        per_point = np.linalg.norm(end - start) / n / speed
        grip = self.grip if grip is None else grip
        for i in range(1, n + 1):
            q = self._solve(start + (end - start) * i / n, rot, what)
            steps = max(1, int(round(per_point / self.sim.control_dt)))
            q0 = self.q.copy()
            for k in range(1, steps + 1):
                self._step(q0 + (q - q0) * k / steps, grip)
            self.q = q
        self.grip = grip

    def _gripper(self, width: float, extra_s: float = 0.3) -> None:
        """Move the fingers to ``width`` (per finger, m) and wait for the slow motor to get there."""
        seconds = abs(width - self.sim.gripper_applied) / self.sim.gripper_speed + extra_s
        self.grip = width
        for _ in range(int(math.ceil(seconds / self.sim.control_dt))):
            self._step(self.q, self.grip)

    def _pinch(self) -> np.ndarray:
        return self.ik.fk(self.q)[0]

    def _rot(self) -> np.ndarray:
        return self.ik.fk(self.q)[1]

    def _home(self) -> None:
        if self.holding:
            return
        pinch = self._pinch()
        if pinch[2] < geo.BENCH_Z + 0.16:   # straight up first, out of the racks
            up = pinch + (0.0, 0.0, 0.03)
            q = self.ik.reach(up, self._rot(), self.q)
            if q is not None:
                self._joints(q, speed=0.5)
        self._joints(READY, self.grip, speed=JOINT_SPEED)

    def _recover(self) -> None:
        """After a failed skill: let go of whatever is held (gently, where it is) and go home."""
        try:
            if self.holding:
                self._gripper(0.03)
                self.holding = None
            self._home()
        except SkillFailure:
            self._joints(READY, 0.03)

    # --- state ------------------------------------------------------------------------------------------------------

    def _vessel(self):
        return self.sim.pose("vessel")

    def _cap_on(self) -> bool:
        return self.sim.has_cap and self.monitor.cap_on(self.sim.snapshot())

    def _grasp_rotation(self, kind: str, twist_deg: float = 0.0) -> np.ndarray:
        if kind == "cap":
            return self.ik.grasp_rotation(twist=math.radians(twist_deg))
        return self.ik.grasp_rotation(yaw=math.radians(twist_deg), tilt=GRIP[self.container]["tilt"])

    def _open_width(self) -> float:
        """How wide to come in for a body grip: past the cap too (a tube's cap is 3.5 mm wider than its body, and
        the fingers pass beside it on the way down)."""
        return max(self.g.body_radius, self.g.cap_radius)

    def _body_point(self) -> np.ndarray:
        """Where a body grip closes. A tube in the holder is gripped 7 mm higher than elsewhere, to keep the
        fingertips off the holder's top; elsewhere lower, to keep the pads off the cap's skirt."""
        pos, quat = self._vessel()
        z = GRIP[self.container]["z"]
        if self.container == "tube_50ml" and np.linalg.norm(pos[:2] - np.asarray(geo.HOLDER)) < 0.01:
            z += HOLDER_GRIP_RAISE
        return pos + Rotation.from_quat(quat).apply([0.0, 0.0, z])

    def _cap_grip(self) -> float:
        return CAP_GRIP[self.container]

    def _cap_point(self) -> np.ndarray:
        pos, _ = self.sim.pose("cap")
        return pos - (0.0, 0.0, self._cap_grip())

    def _approach(self, point, rot, width: float, what: str, back: float = 0.05) -> None:
        """Open to ``width``, come in along the approach axis from ``back`` behind ``point``, stop at it."""
        approach = rot[:, 0]
        pre = np.asarray(point) - approach * back
        self._pose(pre, rot, what, grip=width)   # (coming to a cap from away: _arrive_above first)
        self._gripper(width, extra_s=0.0)
        self._line(pre, point, rot, what)

    def _grasp(self, point, rot, radius: float, what: str, back: float = 0.05, open_to: float | None = None) -> None:
        """Come in open to ``open_to`` (default: ``radius``) plus clearance, close on ``radius``."""
        self._approach(point, rot, (open_to or radius) + FINGER_CLEARANCE, what, back=back)
        self._gripper(0.0, extra_s=0.5)   # close: the drive squeezes once its target passes the object

    def _release(self, width: float, back: float = 0.05) -> None:
        self._gripper(width, extra_s=0.2)
        rot = self._rot()
        start = self._pinch()
        q = self.ik.reach(start - rot[:, 0] * back, rot, self.q)
        if q is not None:
            self._line(start, start - rot[:, 0] * back, rot, "away")

    # --- skills -------------------------------------------------------------------------------------------------

    def pick(self, grasp: str) -> SkillResult:
        noun = CONTAINERS[self.container].noun
        if self.holding:
            raise SkillFailure(f"already holding the {noun}")
        if grasp == "cap":
            if not self._cap_on():
                raise SkillFailure(f"there is no cap on the {noun} to grip")
            rot = self.ik.grasp_rotation(tilt=CARRY_TILT)
            self._grasp(self._cap_point(), rot, self.g.cap_radius, f"the {noun}'s cap")
        else:
            rot = self._grasp_rotation("body")
            self._grasp(self._body_point(), rot, self.g.body_radius, f"the {noun}", open_to=self._open_width())
        self.picked_from = self._vessel()[0].copy()
        start_z = self.picked_from[2]
        pinch = self._pinch()
        self._line(pinch, pinch + (0.0, 0.0, LIFT), self._rot(), "up")
        self.holding = grasp
        self.pour_grip = False
        risen = self._vessel()[0][2] - start_z
        if risen < LIFT * 0.5:
            raise SkillFailure(f"the gripper closed, but the {noun} did not come up with it")
        return SkillResult(True, f"Holding the {noun} by its {grasp}, {risen * 100:.0f} cm up.", self.images(["scene"]))

    def place(self, location: str) -> SkillResult:
        noun = CONTAINERS[self.container].noun
        if not self.holding:
            raise SkillFailure(f"not holding the {noun}")
        destination = np.array(geo.place_positions(self.container, self.vessel.stand)[location])
        self._set_down(destination, location.replace("_", " "))
        self._home()
        return SkillResult(True, f"Set the {noun} down at {location.replace('_', ' ')} and let go.",
                           self.images(["scene"]))

    def _set_down(self, destination: np.ndarray, what: str) -> None:
        """Carry the held vessel over ``destination`` (its origin there), go down, let go, back off."""
        vessel_pos, _ = self._vessel()
        offset = self._pinch() - vessel_pos   # the grip, as it is now
        rot = self._rot()
        transit_z = geo.BENCH_Z + TRANSIT_CLEARANCE[self.container] + offset[2]
        pinch = self._pinch()
        if pinch[2] < transit_z:
            self._line(pinch, (*pinch[:2], transit_z), rot, "up")
        above = np.array([*(destination[:2] + offset[:2]), max(transit_z, self._pinch()[2])])
        self._line(self._pinch(), above, rot, f"above {what}")
        # The wells leave ~1.5 mm round a tube: correct for where the vessel's bottom really is (it may hang a
        # little off in the grip), let it settle, and check again, before going down.
        for _ in range(3):
            for _ in range(8):
                self._step(self.q, self.grip)
            error = destination[:2] - self._vessel()[0][:2]
            if np.linalg.norm(error) < 0.0004:
                break
            self._line(self._pinch(), self._pinch() + (*error, 0.0), rot, f"above {what}", speed=0.02)
        offset = self._pinch() - self._vessel()[0]
        down = destination + offset - (0.0, 0.0, 0.001)   # all the way down: a tube left high in the holder's
        self._line(self._pinch(), down, rot, what, speed=0.02)   # cone stays high
        if TRACE:
            pos, quat = self._vessel()
            print(f"[set_down] {what}: vessel at {np.round(pos, 4)} (wanted {np.round(destination, 4)}), "
                  f"tilt {Monitor.tilt_deg(quat):.1f} deg, fingers {self.sim.finger_forces()}", flush=True)
        width = (self.g.cap_radius if self.holding == "cap" else self.g.body_radius) + FINGER_CLEARANCE
        self.holding = None
        self._release(width)

    def rotate(self, degrees: float) -> SkillResult:
        noun = CONTAINERS[self.container].noun
        if self.holding:
            raise SkillFailure(f"put the {noun} down first")
        note = ""
        degrees = float(np.clip(degrees, -180.0, 180.0))
        if abs(degrees) < 1.0:
            return SkillResult(True, "Nothing to turn.", self.images(["wrist"]))
        # One grip turns it at most 90 degrees (the wrist reaches +-45 degrees about a leaned grip): regrip between.
        parts = int(math.ceil(abs(degrees) / 90.0 - 1e-9))
        for _ in range(parts):
            step = degrees / parts
            start, end = -step / 2, step / 2
            rot0 = self._grasp_rotation("body", start)
            point = self._body_point()
            self._grasp(point, rot0, self.g.body_radius, f"the {noun}", open_to=self._open_width())
            # Turn it where it stands, barely lifted: unpressed, neither a rack's well nor the holder's seat holds
            # it, and a vessel lifted clear can slide down in the fingers as it turns.
            lift = 0.003
            self._line(point, point + (0.0, 0.0, lift), rot0, "up")
            steps = max(2, int(abs(step) / 5))
            for i in range(1, steps + 1):
                rot = self._grasp_rotation("body", start + (end - start) * i / steps)
                self._pose(point + (0.0, 0.0, lift), rot, "the turn", speed=0.6)
            self._line(point + (0.0, 0.0, lift), point - (0.0, 0.0, 0.001), self._rot(), "down", speed=0.02)
            self._release(self.g.body_radius + FINGER_CLEARANCE)
        self._home()
        return SkillResult(True, f"Turned the {noun} {degrees:.0f} degrees and set it back down{note}.",
                           self.images(["wrist", "scene"]))

    def _held_still(self) -> bool:
        """Whether the vessel is held against turning when its cap is pressed and turned: a bottle by its weight
        on the bench, a tube by the holder's seat (not by a rack's loose well)."""
        if self.container != "tube_50ml":
            return True
        return bool(np.linalg.norm(self._vessel()[0][:2] - np.asarray(geo.HOLDER)) < 0.006)

    def _arrive_above(self, point, twist_deg: float) -> None:
        """Come to a cap from away: rise where the hand is, cross over at 4.5 cm above the cap with the hand leaned
        (a vertical hand cannot get that high there), then straighten while going down to just above it. Moved
        joint by joint, or in at cap height, the open fingers sweep into the cap or the vessel."""
        width = max(self.g.cap_radius + REGRIP_CLEARANCE, self.sim.gripper_applied)
        point = np.asarray(point, float)
        high = point[2] + 0.045
        lean = self.ik.grasp_rotation(tilt=CARRY_TILT, twist=math.radians(twist_deg))
        start, start_rot = self._pinch(), Rotation.from_matrix(self._rot())
        turn = Rotation.from_matrix(np.stack([start_rot.as_matrix(), lean]))
        from scipy.spatial.transform import Slerp

        slerp = Slerp([0.0, 1.0], turn)
        legs = [((*start[:2], max(high, start[2])), 0.35), ((*point[:2], high), 1.0)]
        here = start
        for target, until in legs:
            target = np.asarray(target, float)
            n = max(2, int(np.linalg.norm(target - here) / 0.01))
            for i in range(1, n + 1):
                frac = i / n
                where = until if until == 1.0 else frac * until
                rot = slerp(min(1.0, where if until < 1.0 else 0.35 + 0.65 * frac)).as_matrix()
                self._pose(here + (target - here) * frac, rot, "the cap from above", grip=width, speed=0.6)
            here = target
        for i in range(1, 7):
            frac = i / 6
            rot = self.ik.grasp_rotation(tilt=CARRY_TILT * (1 - frac), twist=math.radians(twist_deg))
            self._pose(point + (0.0, 0.0, 0.045 + (0.006 - 0.045) * frac), rot, "the cap from above", grip=width,
                       speed=0.4)

    def _twist_range(self, rise: float = 0.015) -> tuple[float, float]:
        """The wrist twists (degrees) the arm can hold a vertical hand at, on the cap as it is now and up to
        ``rise`` above it (an unscrewing cap rises; the hand backs off 8 mm between twists)."""
        point = self._cap_point()
        ok = [a for a in np.arange(-TWIST_LIMIT, TWIST_LIMIT + 0.1, 5.0)
              if all(self.ik.reach(point + (0.0, 0.0, dz), self._grasp_rotation("cap", a), self.q) is not None
                     for dz in (-PRESS, 0.008, rise))]
        if not ok or max(ok) - min(ok) < 60.0:
            raise SkillFailure("the arm cannot turn its wrist far enough at the cap")
        return float(min(ok)) + 2.0, float(max(ok)) - 2.0

    def _twist(self, start_deg: float, end_deg: float, follow: bool = True, hold_if=None) -> float:
        """Grip the cap at ``start_deg`` wrist twist, turn to ``end_deg``, moving along the thread's helix if
        ``follow``. Returns how far the cap turned relative to the vessel (degrees, + = anticlockwise)."""
        self.phase = f"twist {start_deg:.0f} -> {end_deg:.0f}"
        log = []

        def mark(what):
            if TRACE:
                log.append(f"{what} {self.monitor.cap_turn_deg():.0f}")

        point = self._cap_point()
        rot = self._grasp_rotation("cap", start_deg)
        mark("start")
        if np.linalg.norm(self._pinch() - point) > 0.03:
            self._arrive_above(point, start_deg)
        self._approach(point, rot, self.g.cap_radius + REGRIP_CLEARANCE, "the cap", back=0.006)
        mark("approached")
        self._gripper(0.0, extra_s=0.6)
        mark("closed")
        # Press down while turning: the drive's position error pushes the cap (and the vessel) down, which wedges
        # a tube's conical tip into the holder's seat and loads a bottle onto the bench, so it does not turn too.
        # A tube in a rack's loose well is not held, so pressing would only add thread friction and spin it: turn
        # without pressing there (a loose cap runs down its thread freely until it seats).
        press = PRESS if self._held_still() else 0.0
        self._pose(point - (0.0, 0.0, press), self._grasp_rotation("cap", start_deg), "the cap", speed=0.3)
        mark("pressed")
        before = self.monitor.cap_turn_deg()
        steps = max(2, int(abs(end_deg - start_deg) / 3))
        for i in range(1, steps + 1):
            angle = start_deg + (end_deg - start_deg) * i / steps
            rise = threads.PITCH * (angle - start_deg) / 360.0 if follow else 0.0
            self._pose(point + (0.0, 0.0, rise - press), self._grasp_rotation("cap", angle), "the twist",
                       speed=0.7)
        turned = self.monitor.cap_turn_deg() - before
        mark("twisted")
        if hold_if is not None and hold_if():   # done twisting: keep hold of the cap
            self.cap_held = True
            if TRACE:
                print("[twist] " + ", ".join(log) + ", holding", flush=True)
            return turned
        self._gripper(self.g.cap_radius + REGRIP_CLEARANCE, extra_s=0.1)
        mark("opened")
        pinch = self._pinch()
        self._line(pinch, pinch + (0.0, 0.0, 0.012), self._rot(), "up")
        mark("lifted")
        if TRACE:
            print("[twist] " + ", ".join(log), flush=True)
        return turned

    def unscrew_cap(self) -> SkillResult:
        noun = CONTAINERS[self.container].noun
        if self.holding:
            raise SkillFailure(f"put the {noun} down first")
        if not self._cap_on():
            return SkillResult(False, f"There is no cap on the {noun}.", self.images(["scene"]))
        low, high = self._twist_range()
        turned = 0.0
        # The cap is free once its thread clears the neck's: geometrically after RELEASE_TURNS, but the thread has
        # play, so ask for a margin; and if a lift finds it still caught, put it back down and keep turning.
        free_rise = geo.RELEASE_TURNS * threads.PITCH + 0.0015
        start = 0.0

        def free() -> bool:
            rise, _, _ = self.monitor.cap_relative(self.sim.snapshot())
            this = self.monitor.cap_turn_deg() - start
            return rise > free_rise or (turned + this) / 360.0 >= geo.RELEASE_TURNS + 0.5

        for attempt in range(3):
            self.cap_held = False
            for _ in range(8):
                start = self.monitor.cap_turn_deg()
                turned += self._twist(low, high, hold_if=free)
                if self.cap_held:
                    break
            # Lift it off: still holding it after the last twist (or grip it again).
            point, rot = self._pinch(), self._rot()
            if not self.cap_held:
                point = self._cap_point()
                rot = self._grasp_rotation("cap", 0.0)
                self._approach(point, rot, self.g.cap_radius + REGRIP_CLEARANCE, "the cap", back=0.01)
                self._gripper(0.0, extra_s=0.5)
            # Up 6 mm first: a free cap follows the fingers and the vessel stays; a cap still on its thread either
            # stays (the fingers slip) or brings the vessel up with it.
            cap0, vessel0 = self.sim.pose("cap")[0][2], self._vessel()[0][2]
            self._line(point, point + (0.0, 0.0, 0.006), rot, "up", speed=0.01)
            for _ in range(5):
                self._step(self.q, self.grip)
            if self.sim.pose("cap")[0][2] - cap0 > 0.004 and self._vessel()[0][2] - vessel0 < 0.002:
                break
            self._line(self._pinch(), point, rot, "down", speed=0.01)
            self._gripper(self.g.cap_radius + REGRIP_CLEARANCE, extra_s=0.1)
            pinch = self._pinch()
            self._line(pinch, pinch + (0.0, 0.0, 0.008), self._rot(), "up")
        else:
            self._home()
            raise SkillFailure(f"the cap turned {turned:.0f} degrees but did not come free")
        # Straight up until the skirt clears the neck's lip (a vertical hand reaches only ~2 cm above the seat),
        # then lean the hand as it rises: tilting earlier would jam the skirt against the neck.
        rise, _, _ = self.monitor.cap_relative(self.sim.snapshot())
        straight = max(0.004, threads.CAP_H - threads.CAP_TOP_T - rise + 0.002)
        self._line(self._pinch(), self._pinch() + (0.0, 0.0, straight), rot, "up", speed=0.02)
        if self._cap_on():
            self._gripper(self.g.cap_radius + FINGER_CLEARANCE)
            self._home()
            raise SkillFailure(f"the cap turned {turned:.0f} degrees but did not come free")
        self.phase = "carry the cap"
        held = self._pinch()
        for i in range(1, 11):
            tilt = CARRY_TILT * min(1.0, i / 5)
            self._pose(held + (0.0, 0.0, 0.006 * i), self.ik.grasp_rotation(tilt=tilt), "the cap's way up",
                       speed=0.4)
        carry = self.ik.grasp_rotation(tilt=CARRY_TILT)
        rest = np.array([*geo.CAP_REST, geo.BENCH_Z + threads.CAP_H - self._cap_grip() + 0.004])
        self._line(self._pinch(), rest + (0.0, 0.0, 0.05), carry, "above the bench")
        self._line(self._pinch(), rest, carry, "the bench", speed=0.03)
        self._release(self.g.cap_radius + FINGER_CLEARANCE, back=0.04)
        self._home()
        return SkillResult(True, f"Unscrewed the cap ({turned / 360:.1f} turns); it is on the bench beside the "
                                 f"{noun}.", self.images(["scene"]))

    def tighten_cap(self, check: bool) -> SkillResult:
        noun = CONTAINERS[self.container].noun
        if self.holding:
            raise SkillFailure(f"put the {noun} down first")
        if not self._cap_on():
            return SkillResult(False, f"There is no cap on the {noun}.", self.images(["scene"]))
        low, high = self._twist_range(rise=0.008)
        total = 0.0
        for cycle in range(6):
            turned = self._twist(high, low, follow=False)   # clockwise; the thread pulls it down
            total += turned
            if abs(turned) < 15.0:
                break
        self._home()
        if abs(total) < 15.0:
            message = "The cap did not turn: it was already tight."
        else:
            message = f"The cap turned {abs(total):.0f} degrees clockwise before it was snug."
        return SkillResult(True, message, self.images(["scene"]))

    def screw_on_cap(self) -> SkillResult:
        noun = CONTAINERS[self.container].noun
        if self.holding:
            raise SkillFailure(f"put the {noun} down first")
        if not self.sim.has_cap or self._cap_on():
            return SkillResult(False, f"There is no loose cap on the bench to put on the {noun}.",
                               self.images(["scene"]))
        cap_pos, cap_quat = self.sim.pose("cap")
        if Monitor.tilt_deg(cap_quat) > 30:
            raise SkillFailure("the cap is lying on its side; the gripper cannot pick it up like that")
        # Pick it up with the hand leaned (the arm cannot hold a vertical hand that far out and that high), carry
        # it over the vessel, and straighten the hand only on the last centimetre down to the neck.
        self.phase = "screw on: fetch the cap"
        carry = self.ik.grasp_rotation(tilt=CARRY_TILT)
        self._grasp(cap_pos - (0.0, 0.0, self._cap_grip()), carry, self.g.cap_radius, "the cap")
        vessel_pos, _ = self._vessel()
        meet = vessel_pos[2] + self.g.seated_cap_z + threads.ENGAGED_TURNS * threads.PITCH - self._cap_grip()   # threads meet
        pinch = self._pinch()
        high = max(pinch[2], meet) + 0.035
        self._line(pinch, (*pinch[:2], high), carry, "up")
        self._line(self._pinch(), (*vessel_pos[:2], high), carry, f"above the {noun}")
        for i in range(1, 7):
            tilt = CARRY_TILT * (1 - i / 6)
            z = high + (meet + 0.010 - high) * i / 6
            self._pose((*vessel_pos[:2], z), self.ik.grasp_rotation(tilt=tilt), f"above the {noun}", speed=0.4)
        vertical = self.ik.grasp_rotation()
        self.phase = "screw on: lower"
        self._line(self._pinch(), (*vessel_pos[:2], meet - 0.002), vertical, f"onto the {noun}", speed=0.01)
        # Find the thread's start as a hand does: press lightly and turn the cap back (anticlockwise) until it
        # drops onto the start, then turn it on, still held, before the regrip cycles.
        self.phase = "screw on: find the thread"
        p0 = self._pinch()
        for a in np.linspace(0.0, 60.0, 13):
            self._pose(p0 - (0.0, 0.0, 0.002), self._grasp_rotation("cap", a), "the cap", speed=0.4)
        for a in np.linspace(60.0, -60.0, 25):
            sink = 0.003 + threads.PITCH * (60.0 - a) / 360.0
            self._pose(p0 - (0.0, 0.0, sink), self._grasp_rotation("cap", a), "the cap", speed=0.4)
        self._gripper(self.g.cap_radius + REGRIP_CLEARANCE)
        low, high = self._twist_range(rise=0.008)
        for _ in range(10):
            self._twist(high, low, follow=False)
            rise, radial, _ = self.monitor.cap_relative(self.sim.snapshot())
            if rise < 0.0015 and radial < 0.003:
                break
        self._home()
        rise, radial, _ = self.monitor.cap_relative(self.sim.snapshot())
        if rise < 0.0015 and radial < 0.003:
            return SkillResult(True, f"The cap is screwed back on the {noun}, snug.", self.images(["scene"]))
        return SkillResult(False, f"The cap would not screw on (it sits {rise * 1000:.0f} mm high).",
                           self.images(["scene"]))

    def _pinch_from_camera(self) -> np.ndarray:
        """T_pinch_camera (4x4): the wrist camera's pose in the pinch frame (both are fixed to the gripper),
        measured in the simulation (the converted arm's camera mount is not exactly the MuJoCo model's)."""
        if getattr(self, "_t_pinch_cam", None) is None:
            self.sim.render_images()   # refreshes the camera's pose
            view = self.sim.camera_view("wrist")
            p_pin, R_pin = self.ik.fk(self.sim.joint_positions()[:6])
            T_pin, T_cam = np.eye(4), np.eye(4)
            T_pin[:3, :3], T_pin[:3, 3] = R_pin, p_pin
            T_cam[:3, :3], T_cam[:3, 3] = Rotation.from_quat(view.quat).as_matrix(), view.pos
            self._t_pinch_cam = np.linalg.inv(T_pin) @ T_cam
        return self._t_pinch_cam

    def _camera_pose_for(self, point, skip: int = 0) -> np.ndarray | None:
        """Joints that put the wrist camera ~22 cm from ``point``, on the robot's side of it, a little above, looking
        at it (OpenGL camera: -z forward). Tries a few heights, distances and rolls; None if none is reachable."""
        point = np.asarray(point, float)
        base_azimuth = math.atan2(geo.ROBOT_BASE[1] - point[1], geo.ROBOT_BASE[0] - point[0])
        T_pc_inv = np.linalg.inv(self._pinch_from_camera())
        # Straight back towards the robot is often out of reach (the wrist cannot look back at its own base), so
        # also look from up to 60 degrees to either side: a label facing the robot still shows.
        views = [(a, e) for a in (0.0, 35.0, -35.0, 60.0, -60.0) for e in (25.0, 35.0, 45.0, 15.0, 55.0)]
        for side, elevation in views:
            a, e = base_azimuth + math.radians(side), math.radians(elevation)
            u = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
            # The camera sits ~21 cm behind the fingers and ~11 cm to one side: the distance check below keeps
            # the hand out of the object.
            for distance in (0.22, 0.25, 0.27, 0.30, 0.19):
                forward = -u
                right = np.cross(forward, [0.0, 0.0, 1.0])
                right /= np.linalg.norm(right)
                up = np.cross(right, forward)
                for roll in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 180.0):
                    spin = Rotation.from_rotvec(forward * math.radians(roll)).as_matrix()
                    T_cam = np.eye(4)
                    T_cam[:3, :3] = spin @ np.stack([right, up, -forward], axis=1)
                    T_cam[:3, 3] = point + u * distance
                    if np.linalg.norm(T_cam[:2, 3] - np.asarray(geo.ROBOT_BASE[:2])) < 0.12:
                        continue   # the camera over the robot's own base: the arm cannot fold there
                    T_pin = T_cam @ T_pc_inv
                    if (np.linalg.norm(T_pin[:3, 3] - point) < 0.07
                            or T_pin[2, 3] < geo.BENCH_Z + 0.08):   # the hand clear of the object and the bench
                        continue
                    q = self.ik.reach(T_pin[:3, 3], T_pin[:3, :3], self.q)
                    if q is not None:
                        if skip == 0:
                            return q
                        skip -= 1
                        break   # the next candidate: another distance or view, not another roll
        return None

    def examine(self, target: str) -> SkillResult:
        """Hold the wrist camera ~22 cm from the object, looking at it from the robot's side."""
        if self.holding:
            raise SkillFailure("put it down first")
        noun = CONTAINERS[self.container].noun
        if target == noun:
            pos, quat = self._vessel()
            band = BANDS[self.container]["z"]
            point = pos + Rotation.from_quat(quat).apply([0.0, 0.0, (band[0] + band[1]) / 2])
        elif target == "cap":
            point = self.sim.pose("cap")[0]
        elif target == "beaker":
            point = self.sim.pose("beaker")[0] + (0.0, 0.0, 0.06)
        elif target in geo.place_positions(self.container, self.vessel.stand):
            point = np.array(geo.place_positions(self.container, self.vessel.stand)[target]) + (0.0, 0.0, 0.04)
        else:   # petri dish
            x, y, _ = geo.PETRI_DISHES[0]
            point = np.array([x, y, geo.BENCH_Z + 0.01])
        # The IK model does not know what is on the bench: if the arm cannot get to a view (its joints stay well
        # short), go back and try the next one.
        for attempt in range(4):
            best = self._camera_pose_for(point, skip=attempt)
            if best is None:
                raise SkillFailure(f"the wrist camera cannot get a view of the {target}")
            self._joints(best, speed=0.8, hold_s=0.6)
            if np.abs(self.sim.joint_positions()[:6] - best).max() < 0.08:
                break
            self._joints(READY, speed=JOINT_SPEED)
        images = self.images(["wrist"])
        self._joints(READY, speed=JOINT_SPEED)
        return SkillResult(True, f"The wrist camera, close to the {target.replace('_', ' ')}.", images)

    def _pour_grip(self) -> None:
        """Re-grip the held vessel for pouring: set it back down where it came from and take it again with the
        hand leaned POUR_TILT and approaching from POUR_YAW to one side (the arm cannot tip it far enough from
        the carrying grip). Leaves it held 5 cm up."""
        noun = CONTAINERS[self.container].noun
        self.phase = "pour: regrip"
        self._set_down(self.picked_from, "where it was")
        point = self._body_point()
        back = 0.03
        for yaw in (-POUR_YAW, POUR_YAW):
            rot = self.ik.grasp_rotation(yaw=math.radians(yaw), tilt=math.radians(POUR_TILT))
            checks = (point, point + (0.0, 0.0, LIFT), point - rot[:, 0] * back)   # grip, lifted, pre-grasp
            if all(self.ik.reach(p, rot, self.q) is not None for p in checks):
                break
        else:
            raise SkillFailure(f"the arm cannot take the {noun} in a pouring grip there")
        self._grasp(point, rot, self.g.body_radius, f"the {noun}", back=back, open_to=self._open_width())
        self._line(point, point + (0.0, 0.0, LIFT), rot, "up")
        if self._vessel()[0][2] - self.picked_from[2] < LIFT * 0.5:
            raise SkillFailure(f"the gripper closed, but the {noun} did not come up with it")
        self.holding, self.pour_grip = "body", True

    def pour(self, into: str) -> SkillResult:
        noun = CONTAINERS[self.container].noun
        if self.holding != "body":
            raise SkillFailure(f"hold the {noun} by its body first (pick it up)")
        if into == "beaker":
            target = self.sim.pose("beaker")[0] + (0.0, 0.0, geo.BEAKER_HEIGHT + POUR_ABOVE)
        elif into in geo.place_positions(self.container, self.vessel.stand):
            target = np.array(geo.place_positions(self.container, self.vessel.stand)[into]) + (0.0, 0.0, 0.10)
        else:
            x, y, _ = geo.PETRI_DISHES[0]
            target = np.array([x, y, geo.BENCH_Z + 0.05])
        if not self.pour_grip:
            self._pour_grip()
        self.phase = "pour"
        vessel_pos, vessel_quat = self._vessel()
        pinch, rot = self._pinch(), self._rot()
        mouth = vessel_pos + Rotation.from_quat(vessel_quat).apply([0.0, 0.0, self.g.lip_z])
        lever = mouth - pinch   # pinch to mouth, world, upright
        tilt = math.radians(min(self.monitor.spill_deg + 30.0, POUR_MAX_DEG))
        plan = None
        for azimuth in np.radians(np.arange(0.0, 360.0, 15.0)):
            axis = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])   # tip about this horizontal axis
            qs = []
            for frac in np.linspace(0.0, 1.0, 9):
                R = Rotation.from_rotvec(axis * tilt * frac)
                q = self.ik.reach(target - R.apply(lever), R.as_matrix() @ rot, qs[-1] if qs else self.q)
                if q is None:
                    break
                qs.append(q)
            if len(qs) == 9:
                plan = qs
                break
        if plan is None:
            raise SkillFailure(f"the arm cannot reach a pouring position over the {into.replace('_', ' ')}")
        transit_z = geo.BENCH_Z + TRANSIT_CLEARANCE[self.container] + (pinch - vessel_pos)[2]
        if pinch[2] < transit_z:
            self._line(pinch, (*pinch[:2], transit_z), rot, "up")
        self._joints(plan[0], speed=0.5)
        for q in plan[1:]:
            self._joints(q, speed=0.4)
        self._joints(plan[-1], hold_s=1.5)
        for q in reversed(plan[:-1]):
            self._joints(q, speed=0.4)
        poured = self.monitor.events["poured"] is not None
        spilled = self.monitor.events["spilled"] is not None
        where = into.replace("_", " ")
        if poured:
            message = f"Poured the {noun} into the {where}; still holding it."
        elif spilled:
            message = f"Liquid went onto the bench, not into the {where}; still holding the {noun}."
        elif self._cap_on():
            message = f"The cap is on: nothing came out. Still holding the {noun}."
        else:
            message = f"Nothing came out. Still holding the {noun}."
        return SkillResult(True, message, self.images(["scene"]))
