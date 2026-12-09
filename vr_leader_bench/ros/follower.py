"""A follower as a ROS 2 node, for any simulator: the episode logic around a small backend.

The node does what every follower does (docs/ROS_CONTRACT.md): takes the leader's joints from
/leader/joint_states, moves toward them no faster than ``max_joint_speed`` (as a servo bus would),
publishes its own joints and camera images, and runs the episodes: ready -> running -> result,
steered by /teleop/command ("start", "finish", "discard") and reported on /teleop/status.

What is simulator-specific lives in a Backend (see the class below):
    followers/echo.py            copies the leader, no physics: smoke tests on any machine
    followers/autobio_mujoco.py  the AutoBio MuJoCo task this bench was built and validated with
    followers/isaaclab_arena.py  Isaac Lab Arena (a skeleton to fill in on the Arena machine)
"""

from __future__ import annotations

import argparse
from collections import deque
from enum import Enum, auto
from pathlib import Path
import signal
import sys
import threading
import time

import numpy as np

from . import common

CHECK_INTERVAL = 0.1        # s of simulated time between success checks
SUCCESS_SETTLE_TIME = 0.5   # success must hold this long (simulated s) to count
RESULT_DISPLAY_TIME = 2.5   # s the result stays on the board before the next episode
LEADER_FRESH = 0.5          # a leader message older than this (s) is ignored: the arm holds its last command


class SimulationError(RuntimeError):
    """Raised by Backend.step when the episode cannot go on (diverged, invalid state)."""


class Backend:
    """What a simulator must provide. Override everything that raises NotImplementedError.

    Joint vectors are in the robot profile's wire order and units (robots/*.py): arm joints in rad,
    then the gripper in follower units.
    """

    joint_names: tuple[str, ...] = ()   # the profile's wire_joints
    cameras: tuple[str, ...] = ()       # camera names; each is published on common.camera_topic(name)
    control_dt: float = 0.02            # wall and simulated seconds per step() (50 Hz)
    time_limit: float | None = None     # shown on the board; the episode is not cut off
    has_success_check: bool = True      # False: check() is never called, "finish" is taken at face value

    def reset(self, seed: int) -> str:
        """Start a new scene. Returns the task prompt shown to the operator."""
        raise NotImplementedError

    def joint_positions(self) -> np.ndarray:
        """Measured joints, wire order."""
        raise NotImplementedError

    def joint_targets(self) -> np.ndarray:
        """The last commanded joints (wire order), where the speed limit starts from."""
        raise NotImplementedError

    def step(self, targets: np.ndarray) -> None:
        """Command ``targets`` (already speed limited) and advance ``control_dt``. May raise SimulationError."""
        raise NotImplementedError

    def sim_time(self) -> float:
        raise NotImplementedError

    def check(self) -> bool:
        """True while the task is accomplished."""
        return False

    def hint(self) -> list[str]:
        """Lines of task progress for the operator's board (first line: the goal)."""
        return []

    def frames(self) -> dict[str, bytes]:
        """New JPEG frames since the last call, by camera name. Called every tick; return {} if none."""
        return {}

    # Recording. A backend that does not record leaves these as they are.
    def begin_recording(self, directory: Path) -> None:
        pass

    def end_recording(self, meta: dict) -> Path | None:
        """Close the episode's recording, writing ``meta`` with it. Returns where it was saved."""
        return None

    def drop_recording(self) -> None:
        pass

    def close(self) -> None:
        pass


class State(Enum):
    READY = auto()
    RUNNING = auto()
    RESULT = auto()


class FollowerNode:
    def __init__(self, backend: Backend, args, log=print):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from sensor_msgs.msg import CompressedImage, JointState
        from std_msgs.msg import String

        self.backend = backend
        self.args = args
        self._log = log
        self.names = tuple(backend.joint_names)
        self.log_root = Path(args.log_root) if getattr(args, "log_root", None) else None
        self.record = bool(getattr(args, "record", False)) and self.log_root is not None
        self._seed_base = args.seed if args.seed is not None else int(time.time()) % 100000
        self.episode = 0
        self.saved = 0
        self.results = []

        if not rclpy.ok():
            rclpy.init()
        self.node = Node(args.node_name)
        self._CompressedImage = CompressedImage
        self.joint_publisher = self.node.create_publisher(JointState, args.follower_topic, 10)
        self.status_publisher = self.node.create_publisher(String, common.STATUS_TOPIC, 10)
        self.image_publishers = {
            name: self.node.create_publisher(CompressedImage, common.camera_topic(name), common.sensor_qos())
            for name in backend.cameras
        }
        self.leader_command = None
        self.leader_time = -np.inf
        self._commands = deque()
        self.node.create_subscription(JointState, args.leader_topic, self._on_leader, common.sensor_qos())
        self.node.create_subscription(String, common.COMMAND_TOPIC, lambda m: self._commands.append(m.data.strip()), 10)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._spin = threading.Thread(target=self.executor.spin, name="ros-spin", daemon=True)
        self._message, self._color, self._message_until = [], "white", 0.0
        self._stop = False

    # ----- ROS -----

    def _on_leader(self, message) -> None:
        positions = common.positions_by_name(message, self.names)
        if positions is not None:
            self.leader_command = positions
            self.leader_time = time.perf_counter()

    def _publish_frames(self) -> None:
        for name, jpeg in self.backend.frames().items():
            message = self._CompressedImage()
            message.header.stamp = self.node.get_clock().now().to_msg()
            message.header.frame_id = name
            message.format = "jpeg"
            message.data = jpeg
            self.image_publishers[name].publish(message)

    # ----- Episodes -----

    def _new_episode(self) -> None:
        self.seed = self._seed_base + self.episode
        self.prompt = self.backend.reset(self.seed)
        if self.record:
            stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            self.backend.begin_recording(self.log_root / f"{stamp}_{self.episode:03d}")
        self.state = State.READY
        self.score = None
        self._started_at = None
        self._episode_start_time = self.backend.sim_time()
        self._next_check = 0.0
        self._success_time = None

    def _elapsed(self) -> float:
        return self.backend.sim_time() - self._episode_start_time

    def _show(self, lines, color, duration) -> None:
        self._message, self._color, self._message_until = list(lines), color, time.perf_counter() + duration

    def _end(self, lines, color, duration=RESULT_DISPLAY_TIME) -> None:
        self.state = State.RESULT
        self._result_until = time.perf_counter() + duration
        self._show(lines, color, duration)
        self.episode += 1

    def _discard(self, reason: str) -> None:
        self.backend.drop_recording()
        if self._started_at is not None:
            self._log(f"[episode {self.episode}] discarded: {reason}")

    def _finish(self, success: bool | None) -> None:
        """End the episode; success None means the backend has no success check (taken at the operator's word)."""
        wall = time.perf_counter() - self._started_at
        save_dir = None
        if self.record:
            meta = {"operator": "vr_leader_bench", "seed": self.seed, "success": success, "score": self.score,
                    "sim_time": self._elapsed(), "wall_time": wall, "joint_names": list(self.names)}
            save_dir = self.backend.end_recording(meta)
            self.saved += save_dir is not None
        self.results.append((self.seed, success, save_dir))
        self._log(f"[episode {self.episode}] {'success' if success else 'finished'} in {self._elapsed():.1f} s, "
                  f"{'saved as ' + Path(save_dir).name if save_dir else 'not recorded'}")
        self._end(["TASK COMPLETE" if success else "Finished", "Demo saved" if save_dir else "Not recorded",
                   "Next scene in a moment"], "green")

    def _handle_command(self, word: str) -> None:
        if self.state == State.RESULT:
            return
        if word == "start" and self.state == State.READY:
            self.state = State.RUNNING
            self._started_at = time.perf_counter()
            self._log(f"[episode {self.episode}] started (seed {self.seed})")
        elif word == "finish" and self.state == State.RUNNING:
            if not self.backend.has_success_check:
                self._finish(None)
                return
            self.score = float(self.backend.check())
            if self.score >= 0.999:
                self._finish(True)
            else:
                hint = self.backend.hint()
                self._show(["Not complete yet", "Keep going, or press and hold STICK to discard"] + hint[1:], "amber", 3.0)
        elif word == "discard":
            was_running = self.state == State.RUNNING
            self._discard("operator discarded")
            self._end(["Discarded: new scene" if was_running else "New scene"], "amber", 1.0)

    # ----- Control -----

    def _step(self) -> None:
        targets = np.asarray(self.backend.joint_targets(), float).copy()
        if self.leader_command is not None and time.perf_counter() - self.leader_time < LEADER_FRESH:
            limit = self.args.max_joint_speed * self.backend.control_dt
            arm = slice(0, len(targets) - 1)  # the gripper is not speed limited (its units are the follower's)
            targets[arm] += np.clip(self.leader_command[arm] - targets[arm], -limit, limit)
            targets[-1] = self.leader_command[-1]
        try:
            self.backend.step(targets)
        except SimulationError as error:
            self._discard(str(error))
            self._end(["Simulation error: episode discarded"], "red")
            return
        if not self.backend.has_success_check or self._elapsed() < self._next_check:
            return
        self._next_check = self._elapsed() + CHECK_INTERVAL
        if self.backend.check():
            if self._success_time is None:
                self._success_time = self._elapsed()
                self.score = 1.0
        elif self._success_time is not None and self._elapsed() - self._success_time < SUCCESS_SETTLE_TIME:
            self._success_time = None  # Let go before it settled: not yet.
        if self._success_time is not None and self._elapsed() - self._success_time >= SUCCESS_SETTLE_TIME:
            self._finish(True)

    def status(self, now: float) -> dict:
        message, color = [], "white"
        if now < self._message_until:
            message, color = self._message, self._color
        elif self.state == State.READY:
            leader = "" if now - self.leader_time < LEADER_FRESH else " (no leader on " + self.args.leader_topic + ")"
            message = ["Ready. Hold GRIP on the leader to start" + leader]
        elif self.state == State.RUNNING:
            message = list(self.backend.hint())
            if self._success_time is not None:
                message, color = ["Done! Hold it there..."] + message[1:], "green"
        return {
            "episode": self.episode, "state": self.state.name.lower(), "prompt": self.prompt,
            "message": message, "color": color, "elapsed": round(self._elapsed(), 1),
            "limit": self.backend.time_limit, "recording": self.record and self.state == State.RUNNING,
            "saved": self.saved, "score": None,
        }

    def run(self) -> None:
        sys.setswitchinterval(0.0005)
        self._spin.start()
        self._new_episode()
        next_tick = time.perf_counter()
        next_status = 0.0
        next_log = next_tick + 5.0
        try:
            while not self._stop:
                now = time.perf_counter()
                while self._commands:
                    self._handle_command(self._commands.popleft())
                if self.state == State.RUNNING:
                    self._step()
                elif self.state == State.RESULT and now >= self._result_until:
                    if self.args.max_episodes is not None and self.episode >= self.args.max_episodes:
                        break
                    self._new_episode()
                self.joint_publisher.publish(common.joint_state(self.node, self.names, self.backend.joint_positions()))
                self._publish_frames()
                if now >= next_status:
                    next_status = now + 0.1
                    self.status_publisher.publish(common.string_message(self.status(now)))
                if now >= next_log:
                    next_log = now + 5.0
                    leader = "leader ok" if now - self.leader_time < LEADER_FRESH else "no leader"
                    self._log(f"[follower] {self.state.name.lower()}, {leader}, sim time {self._elapsed():.1f} s")
                next_tick += self.backend.control_dt
                delay = next_tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -0.2:
                    next_tick = time.perf_counter()
        finally:
            if self.state != State.RESULT:
                self._discard("follower stopped")
            self.close()

    def stop(self) -> None:
        self._stop = True

    def close(self) -> None:
        import rclpy

        self.backend.close()
        self.executor.shutdown()
        if self._spin.is_alive():
            self._spin.join(timeout=2.0)
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def add_follower_args(parser: argparse.ArgumentParser, record_default: bool = True) -> None:
    """Options every follower takes."""
    parser.add_argument("--leader-topic", default=common.LEADER_TOPIC)
    parser.add_argument("--follower-topic", default=common.FOLLOWER_TOPIC)
    parser.add_argument("--seed", type=int, help="Seed of the first episode; later ones count up from it.")
    parser.add_argument("--max-joint-speed", type=float, default=3.0, help="rad/s, like a servo's speed limit.")
    parser.add_argument("--log-root", type=Path, help="Where recordings go.")
    if record_default:
        parser.add_argument("--no-record", dest="record", action="store_false", help="Do not record demonstrations.")
    parser.add_argument("--max-episodes", type=int, help=argparse.SUPPRESS)


def run_follower(backend: Backend, args, banner: str) -> int:
    node = FollowerNode(backend, args)
    signal.signal(signal.SIGINT, lambda *_: node.stop())
    signal.signal(signal.SIGTERM, lambda *_: node.stop())
    print(banner)
    print(f"  following {args.leader_topic} {list(backend.joint_names)}")
    print(f"  publishing {args.follower_topic}, {common.STATUS_TOPIC}"
          + "".join(f", {common.camera_topic(name)}" for name in backend.cameras))
    node.run()
    return 0

