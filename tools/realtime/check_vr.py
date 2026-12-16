"""End-to-end test client for the isolated two-arm simulation container.

Drive both grips in teleop, or watch the live policy. Measure actual joint
motion on ROS separately from packets received over the WebXR protocol.
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
from time import monotonic

import numpy as np
from PIL import Image
import rclpy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from websockets.exceptions import ConnectionClosed

from vr_leader_bench.fake_headset import FakeHeadset, controller, fetch
from vr_leader_bench.ros import common
from vr_leader_bench.vr.scene import MESSAGE_STATE, MESSAGE_VIDEO, unpack_state


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


class Client(FakeHeadset):
    def __init__(self, url, mode, switch=False):
        super().__init__(url, self.input)
        self.mode = mode
        self.menu = [{"task": "lift_bottle"}, {"mode": "demo"}] if switch else []
        self.task = "lift_bottle" if switch else "lift_tube"
        self.start_at = self.first = self.end = None
        self.panels = {}
        self.states = 0
        self.finished = False

    def input(self, _):
        t = monotonic() - self.start_at if self.start_at is not None else -1.
        phase = max(0., t - 1)
        wave = math.sin(1.2 * phase) * min(1., phase)
        return {
            hand: controller(
                [0.16 + 0.021 * wave, sign * (0.30 + 0.010 * wave), 0.27 + sign * 0.013 * wave],
                squeeze=0.5 < t < 7, stick_y=sign * 0.9 * math.sin(1.6 * phase),
                stick=hand == "right" and 7.5 < t < 9.5,
            )
            for hand, sign in (("left", 1), ("right", -1))
        }

    def _receive(self):
        try:
            for message in self._socket:
                if isinstance(message, str):
                    v = json.loads(message)
                    if v.get("t") != "status":
                        continue
                    if self.menu and v.get("state") == "ready" and v.get("mode") == "teleop":
                        current = "lift_tube" if len(self.menu) == 2 else self.task
                        if v.get("task") == current:
                            self._socket.send(json.dumps({"t": "menu", **self.menu.pop(0)}))
                        continue
                    if v.get("mode") != self.mode or v.get("task") != self.task:
                        continue
                    self.status = v
                    if v["state"] == "ready" and self.mode == "teleop" and self.start_at is None:
                        self.start_at = monotonic()
                    if v["state"] == "running" and self.first is None:
                        self.first = monotonic()
                    if v["state"] == "result" and self.first is not None:
                        self.end = monotonic()
                        self.finished = True
                        return
                elif self.first is not None:
                    if message[0] == MESSAGE_STATE:
                        self.state = unpack_state(message)
                        self.states += 1
                    elif message[0] == MESSAGE_VIDEO:
                        panel = message[1]
                        count = self.panels.get(panel, (0, None))[0]
                        self.panels[panel] = count + 1, message[4:]
        except (ConnectionClosed, OSError):
            pass


def main(check_mode):
    switch = check_mode == "switch"
    mode = "demo" if switch else check_mode
    initial_mode = "teleop" if switch else mode
    url = "http://127.0.0.1:" + os.environ["VR_LOCAL_PORT"]
    rclpy.init()
    node = rclpy.create_node("ehsbench_simulation_check")
    status = {}
    joints = []
    heights = []
    deadline = monotonic() + 480

    def observe(msg):
        if status.get("state") == "running":
            joints.append([monotonic(), *msg.position])

    def scene(msg):
        if status.get("state") == "running":
            heights.append(json.loads(msg.data)["bodies"]["vessel"][2])

    node.create_subscription(String, common.STATUS_TOPIC, lambda m: status.update(json.loads(m.data)), 10)
    node.create_subscription(JointState, common.FOLLOWER_TOPIC, observe, common.sensor_qos())
    node.create_subscription(String, common.SCENE_STATE_TOPIC, scene, common.sensor_qos())
    client = Client(url, mode, switch)
    started = False
    try:
        # Do not send any commands until the local simulation itself has
        # advertised the expected task on this container's ROS domain.
        while monotonic() < deadline and not client.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
            if not started and status.get("task") == "lift_tube":
                check(status["mode"] == initial_mode, "Unexpected follower mode")
                fetch(url, "/")
                client.start()
                check(client.connected.wait(10), "Could not connect to the VR leader")
                started = True
        check(client.finished, "No episode result reached the simulated headset")
        check(not client.menu and status.get("task") == client.task and status.get("mode") == mode,
              "The follower did not enter the requested scene and mode")
        mesh = json.loads(fetch(url, "/scene.json"))
        check(len(fetch(url, "/scene.bin")) == mesh["binaryBytes"], "Incomplete headset geometry")
    finally:
        if started:
            client.stop()
        node.destroy_node()
        rclpy.shutdown()
    check(len(joints) > 60 and heights, "Missing follower state")
    q = np.asarray(joints)
    check(q.shape[1] == 15 and np.isfinite(q).all(), "Invalid two-arm joint state")
    motion = np.ptp(q[:, 1:], axis=0).reshape(2, 7)
    span = client.end - client.first
    joint_hz = (len(joints) - 1) / (q[-1, 0] - q[0, 0])
    panels = {}
    for index, (count, jpeg) in client.panels.items():
        with Image.open(io.BytesIO(jpeg)) as image:
            check(image.format == "JPEG" and image.size == (640, 480) and np.std(np.asarray(image)) > 1,
                  f"Invalid image for panel {index}")
        panels[index] = count / span
    report = dict(mode=mode, task=client.task, switched=switch,
                  follower_hz=joint_hz, state_hz=client.states / span, panel_hz=panels,
                  joint_motion=motion.tolist(), vessel_rise_m=max(heights) - heights[0],
                  controller_hz=client.rate, triangles=mesh["triangles"], result=client.status["message"])
    print("EHSBench VR check", json.dumps(report, sort_keys=True), flush=True)
    check(joint_hz > 29.0, "Follower did not sustain the paced 30 Hz control rate")
    check(client.states / span > 45, "Fewer than 45 state packets per second")
    check(len(panels) == 3 and min(panels.values()) > 7.4, "Expected three active 8 Hz panels")
    if mode == "demo":
        check(report["vessel_rise_m"] >= 0.15 and "DEMO: TASK COMPLETE" in report["result"],
              "The simulated robot did not complete the lift")
    else:
        check(np.all(motion[:, :6].max(axis=1) > 0.01) and np.all(motion[:, 6] > 0.005),
              "Both arms and grippers must move")


if __name__ == "__main__":
    main(sys.argv[1])
