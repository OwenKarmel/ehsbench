"""End-to-end test client for the isolated two-arm simulation container.

Drive both grips in teleop, or watch the live policy. Measure actual joint
motion on ROS separately from packets received over the WebXR protocol.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic, time_ns
from urllib.error import URLError

import numpy as np
import rclpy
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import String
from websockets.exceptions import ConnectionClosed

from ehsbench.arena.timing import (
    CameraImages, active_camera_span, confirmed_pixels, grip_response, grip_trials, host_video_age, jpeg_delays, ros_camera_rates,
    video_recovery,
)
from vr_leader_bench.fake_headset import FakeHeadset, controller, fetch
from vr_leader_bench.ros import common
from vr_leader_bench.vr.scene import MESSAGE_STATE, MESSAGE_VIDEO, unpack_state
from vr_leader_bench.vr.video import check_browser_video, frame_metrics, read_stamp


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


class Client(FakeHeadset):
    # This checker uses a private loopback socket. Recover a stalled TLS
    # handshake within the ten-second connection window, before sending input.
    handshake_timeouts = (3., 5.)

    def __init__(self, url, mode, task, switch=False, gesture=None, browser=False, cycles=1):
        # In browser teleop the protocol client only watches. Only the real
        # application running inside Chromium will send controller messages.
        drive = browser and mode == "teleop"
        super().__init__(url, None if drive else self.input, rate=float(os.environ.get("VR_INPUT_HZ", "72")),
                         immersive=not drive)
        self.mode = mode
        self.gesture = gesture
        self.cycles = cycles
        self.menu = [{"task": "lift_bottle"}, {"mode": "demo"}] if switch else []
        self.task = "lift_bottle" if switch else task
        self.start_at = self.first = self.end = None
        self.pause_ms = float(os.environ.get("VR_STALL_MS", "0")) if browser else 0.
        self.pause_at_ms = None
        self.pauses = []
        self.panels = {}
        self.state_times = []
        self.input_times = []
        self.finished = False
        self.end_ms = None

    def input(self, _):
        now = monotonic()
        if self.first is not None and self.end is None:
            self.input_times.append(now)
        return self.hands(now - self.start_at if self.start_at is not None else -1.)

    def hands(self, t):
        if self.gesture is not None:
            return self.gesture(t)
        phase = max(0., t - 1)
        wave = math.sin(1.2 * phase) * min(1., phase)
        moving = 6 * self.cycles
        return {
            hand: controller(
                [0.16 + 0.021 * wave, sign * (0.30 + 0.010 * wave), 0.27 + sign * 0.013 * wave],
                squeeze=0.5 < t < moving + 1, stick_y=sign * 0.9 * math.sin(1.6 * phase),
                # Cycle the main camera twice without touching the wrist feeds.
                b=hand == "right" and 0 < t < moving and 2.5 < t % 3 < 2.68,
                stick=hand == "right" and moving + 1.5 < t < moving + 3.5,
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
                        if self.pause_ms:
                            # Arm only on this task's running status, after
                            # any scene or mode changes. Leave the uplink alone.
                            self.pause_at_ms = time_ns() / 1e6 + 4000
                            start = self.first + 4
                            self.pauses.append((start, start + self.pause_ms / 1000))
                    if v["state"] == "result" and self.first is not None:
                        self.end = monotonic()
                        self.end_ms = time_ns() / 1e6
                        self.finished = True
                        return
                elif self.first is not None:
                    received = monotonic()
                    if message[0] == MESSAGE_STATE:
                        self.state = unpack_state(message)
                        self.state_times.append(received)
                    elif message[0] == MESSAGE_VIDEO:
                        panel = message[1]
                        self.panels.setdefault(panel, []).append((received, time_ns(), message[4:]))
        except (ConnectionClosed, OSError):
            pass


def run_browser(client):
    """A simulated headset confined to the test container's loopback.

    Feed grip-space poses into the test XR session. The app still has to
    sample the controllers, transform poses, and send input over WSS. The
    ordinary leader solves IK and the follower checks task success.
    """
    from tools.browser_video import observe, open_browser, wait_for_video
    from tools.video_link import browser_link

    # Limit software rendering threads on hosts with many cores. This only
    # changes the new thread and its child processes, never the simulator.
    if cpus := os.environ.get("VR_BROWSER_CPUS"):
        os.sched_setaffinity(0, {int(i) for i in cpus.split(",")})
    eye_size = int(os.environ.get("VR_EYE_SIZE", "384"))
    rtt = float(os.environ.get("VR_RTT_MS", "0"))
    mbps = float(os.environ.get("VR_DOWN_MBPS", "0"))
    sync = os.environ.get("VR_SYNC_PANELS")
    cadence = os.environ.get("VR_VIDEO_CADENCE")
    wrist_layout = os.environ.get("VR_WRIST_LAYOUT", "0")
    if wrist_layout not in ("0", "1"):
        raise ValueError("Use VR_WRIST_LAYOUT=1 to enlarge wrists or 0 for a single row")
    if cadence not in (None, "0", "1"):
        raise ValueError("Use VR_VIDEO_CADENCE=1 to enable or 0 to disable")
    gpu = os.environ.get("VR_BROWSER_GPU", "0")
    if gpu not in ("0", "1"):
        raise ValueError("Use VR_BROWSER_GPU=1 for EGL or 0 for software WebGL")
    if not 1 <= eye_size <= 4096 or not 1 <= client.rate <= 240:
        raise ValueError("Invalid simulated headset dimensions or refresh rate")
    if sync not in (None, "0", "1") or not (0 <= rtt < math.inf and 0 <= mbps < math.inf):
        raise ValueError("Invalid VR_SYNC_PANELS, VR_RTT_MS or VR_DOWN_MBPS")
    if client.pause_ms and not (0 < client.pause_ms <= 1000 and mbps > 0):
        raise ValueError("Use VR_STALL_MS between 0 and 1000 with positive VR_DOWN_MBPS")
    with ExitStack() as stack:
        url = stack.enter_context(browser_link(client.base_url + "/", rtt, mbps, pauses=client.pauses))
        page = open_browser(stack, url, "cameras", xr_hz=client.rate, eye_size=eye_size, camera_demo=True, timeout=90,
                            hardware=gpu == "1", sync_panels=None if sync is None else sync == "1",
                            cadence=None if cadence is None else cadence == "1",
                            wrist_layout=wrist_layout == "1",
                            report=os.environ.get("VR_HEADSET_REPORT") == "1")
        if client.mode == "teleop":
            page.wait_for_function("""task => benchDebug.status?.state === 'ready' &&
                benchDebug.status.mode === 'teleop' && benchDebug.status.task === task &&
                benchDebug.armVisuals.length === 2""", arg=client.task)
            wait_for_video(page)
            hz, duration = 240, client.gesture.duration if client.gesture else 6 * client.cycles + 4
            track = [client.hands(i / hz) for i in range(hz * duration)]
            script = "track => { window.probe.track = track; }"
            if hasattr(client.gesture, "bias_mm"):
                script = Path(__file__).with_name("vr_visual.js").read_text()
            # Large hand tracks take seconds to serialize as individual
            # Playwright objects. Transfer plain data once before starting.
            page.evaluate(f"text => ({script})(JSON.parse(text))", json.dumps(dict(hz=hz, samples=track), allow_nan=False))
        report = observe(page, episode=True, seconds=None, timeout=480, trace=True)
        events = report.pop("frameEvents")
        if client.pause_ms:
            check(client.pause_at_ms is not None, "No active episode for the browser downlink pause")
            report["downlink_pause"] = video_recovery(events, report["hostTimeOriginMs"],
                                                     client.pause_at_ms, client.pause_ms)
        if client.gesture:
            report["closures"] = page.evaluate("probe.track.closures ?? []")
            if hasattr(client.gesture, "bias_mm"):
                report["alignment"] = page.evaluate("probe.track.result")
                report["alignment"]["biasMm"] = client.gesture.bias_mm
        report.update(simulated_xr=True, eye_size=eye_size, target_hz=client.rate, rtt_ms=rtt, down_mbps=mbps,
                      wrist_layout=wrist_layout == "1")
        return report, events


def gaps(times):
    check(len(times) > 1, "Insufficient samples for timing")
    intervals = 1000 * np.diff(times)
    return dict(samples=len(times), p95_ms=float(np.percentile(intervals, 95)), max_ms=float(intervals.max()),
                jitter_ms=float(intervals.std()))


def main(check_mode, camera_hz=30.):
    check(1 <= camera_hz <= 30, "Camera checks support rates from 1 to 30 Hz")
    switch = check_mode == "switch"
    gesture = None
    if check_mode == "lift":
        from vr_lift import LiftGesture

        gesture = LiftGesture()
    elif check_mode == "visual":
        from vr_lift import VisualLift

        gesture = VisualLift(os.environ.get("VR_VISUAL_BIAS_MM", "3,-4"))
    elif check_mode == "latency":
        from vr_lift import GripPulses

        gesture = GripPulses()
    mode = "demo" if switch else "teleop" if gesture else check_mode
    initial_mode = "teleop" if switch else mode
    task = os.environ.get("VR_CHECK_TASK", "lift_tube")
    target = min(camera_hz, float(os.environ.get("STREAM_FPS", "30")))
    check(target > 0, "A VR delivery check requires cameras")
    budget = None
    if "VR_CHECK_P95_MS" in os.environ:
        budget = float(os.environ["VR_CHECK_P95_MS"])
        check(0 < budget < math.inf, "Choose a positive finite --p95-video-ms")
    url = "https://127.0.0.1:" + os.environ["VR_PORT"]
    rclpy.init()
    node = rclpy.create_node("ehsbench_simulation_check")
    status = {}
    rest = {}
    joints = []
    commands, positions = [], []
    last_joint_ms = None
    heights = []
    deadline = monotonic() + 480

    def grip_sample(msg):
        stamp = msg.header.stamp
        return stamp.sec * 1000 + stamp.nanosec / 1e6, msg.position[-1]

    def starting_pose(side, msg):
        if side in rest or status.get("state") != "ready" or not status.get("reset_ns"):
            return
        stamp = msg.header.stamp
        if stamp.sec * 10**9 + stamp.nanosec >= status["reset_ns"]:
            rest[side] = np.asarray(msg.position, float)

    def observe(msg):
        nonlocal last_joint_ms
        starting_pose("follower", msg)
        if status.get("state") == "running":
            last_joint_ms = time_ns() / 1e6
            joints.append([monotonic(), *msg.position])
            if gesture and browser:
                positions.append(grip_sample(msg))

    def scene(msg):
        if status.get("state") == "running":
            heights.append(json.loads(msg.data)["bodies"]["vessel"][2])

    node.create_subscription(String, common.STATUS_TOPIC, lambda m: status.update(json.loads(m.data)), 10)
    node.create_subscription(JointState, common.FOLLOWER_TOPIC, observe, common.sensor_qos())
    node.create_subscription(String, common.SCENE_STATE_TOPIC, scene, common.sensor_qos())
    browser = os.environ.get("VR_CHECK_BROWSER") == "1"
    check(browser or check_mode not in ("latency", "visual"), "This test requires the browser probe")
    if mode == "teleop":
        def observe_leader(msg):
            starting_pose("leader", msg)
            if gesture and browser:
                commands.append(grip_sample(msg))

        node.create_subscription(JointState, common.LEADER_TOPIC, observe_leader, common.sensor_qos())
    cycles = int(os.environ.get("VR_CHECK_CYCLES", "1"))
    client = Client(url, mode, task, switch, gesture, browser, cycles)
    workers = ExitStack()
    browser_run = browser_report = browser_draws = None
    cameras = {name: [] for name in ("top", "left_wrist", "right_wrist", "side")}

    def camera_message(msg):
        if status.get("task") == client.task and status.get("mode") == mode and status.get("state") == "running":
            tag = read_stamp(memoryview(msg.data))
            check(tag and tag.captured_ns == msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec,
                  f"Missing or incorrect capture stamp for {msg.header.frame_id}")
            # Match the source identity. The leader extends the metadata
            # without decoding the JPEG. Never retain a second copy of the pixels.
            cameras[msg.header.frame_id].append((tag.ready_ns, (tag.stream, tag.sequence)))

    for name in cameras:
        node.create_subscription(CompressedImage, common.camera_topic(name), camera_message, common.camera_qos())
    started = False
    retry_at = 0.0
    connect_deadline = None
    try:
        # Do not send any commands until the local simulation itself has
        # advertised the expected task on this container's ROS domain.
        while monotonic() < deadline and not client.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
            if browser_run and browser_run.done():
                browser_run.result()  # Propagate page errors promptly.
            if not started and status.get("task") == task and monotonic() >= retry_at:
                check(status["mode"] == initial_mode, "Unexpected follower mode")
                # The follower and leader initialize independently.
                if connect_deadline is None:
                    connect_deadline = monotonic() + 30
                try:
                    page = fetch(url, "/")
                    plain = "http://127.0.0.1:" + os.environ["VR_LOCAL_PORT"]
                    check(fetch(plain, "/") == page and page, "HTTP and HTTPS must serve the same VR client")
                except URLError:
                    if monotonic() >= connect_deadline:
                        raise
                    retry_at = monotonic() + .25
                    continue
                client.start()
                check(client.connected.wait(10), "Could not connect to the VR leader")
                started = True
                if browser:
                    pool = workers.enter_context(ThreadPoolExecutor(max_workers=1))
                    browser_run = pool.submit(run_browser, client)
        check(client.finished, "No episode result reached the simulated headset")
        check(not client.menu and status.get("task") == client.task and status.get("mode") == mode,
              "The follower did not enter the requested scene and mode")
        if browser_run:
            browser_report, browser_draws = browser_run.result(timeout=10)
        mesh = json.loads(fetch(url, "/scene.json"))
        check(len(fetch(url, "/scene.bin")) == mesh["binaryBytes"], "Incomplete headset geometry")
    finally:
        if started:
            client.stop()
        node.destroy_node()
        rclpy.shutdown()
        workers.close()
    check(len(joints) > 60 and heights, "Missing follower state")
    q = np.asarray(joints)
    check(q.shape[1] == 15 and np.isfinite(q).all(), "Invalid two-arm joint state")
    motion = np.ptp(q[:, 1:], axis=0).reshape(2, 7)
    span = client.end - client.first
    joint_hz = (len(joints) - 1) / (q[-1, 0] - q[0, 0])
    panels = {}
    timing = dict(follower=gaps(q[:, 0]), states=gaps(client.state_times))
    if browser and mode == "teleop":
        if gesture:
            sticks = browser_report.pop("closures")
            check(sticks, "Missing virtual right-stick onset")
            wrist = [e for e in browser_draws if e["panel"] == 2 and e["confirmed"] >= sticks[0]]
            origin = browser_report["hostTimeOriginMs"]
            if check_mode == "latency":
                check(len(sticks) == gesture.count, "The virtual right stick missed a pulse")
                timing["grip_trials"] = grip_trials(sticks, wrist, commands, positions, time_origin_ms=origin)
                timing["grip_trials"].update(period_s=gesture.period, pixel_baseline_ms=gesture.pixel_baseline_ms)
            else:
                timing["grip_response"] = grip_response(sticks[0], wrist, commands, positions, time_origin_ms=origin)
        input_hz = browser_report["sentInputHz"]
        timing["inputs"] = dict(samples=browser_report["inputs"], p95_ms=browser_report["p95InputGapMs"],
                                jitter_ms=browser_report["inputJitterMs"])
    else:
        input_hz = len(client.input_times) / span
        timing["inputs"] = gaps(client.input_times)
    # Decode after the timed interval so validation cannot delay the network reader.
    published = [item for packets in cameras.values() for item in packets]
    # A demo can already be running while the headset downloads the scene.
    # Count ROS frames over the time covered by the follower observations.
    ros_span, camera_rates = ros_camera_rates({k: len(v) for k, v in cameras.items()}, len(joints), joint_hz)
    # A completed simulation may hold the final pose while the success
    # condition settles. Time that interval independently of the cameras.
    source = client.status["camera_window"]
    step_hz = source["steps"] * 1000 / (source["end_ms"] - source["first_ms"])
    ros_active_s = active_camera_span(ros_span, last_joint_ms + 1000 / joint_hz, source)
    ws_active_s = active_camera_span(span, client.end_ms, source)
    ros_active = {name: len(packets) / ros_active_s for name, packets in cameras.items()}
    ws_active = {i: len(packets) / ws_active_s for i, packets in client.panels.items()}
    changes, video, transport = {}, {}, {}
    arrivals_by_capture = {}
    for index, packets in client.panels.items():
        timestamps, arrivals, images = zip(*packets)
        timing[f"panel_{index}"] = gaps(timestamps)
        stamps = [read_stamp(image) for image in images]
        video[index] = frame_metrics(arrivals, stamps)
        transport[index] = jpeg_delays(published, [(end, (t.stream, t.sequence)) for end, t in zip(arrivals, stamps)])
        video[index]["first_to_last_hz"] = (len(packets) - 1) / (timestamps[-1] - timestamps[0])
        audit = CameraImages(f"panel {index}")
        images_by_id = {}
        for jpeg, received, tag in zip(images, arrivals, stamps):
            images_by_id[tag.stream, tag.sequence] = audit.add(jpeg)
            arrivals_by_capture.setdefault((tag.sequence, tag.captured_ns), {})[index] = received
        if browser_report:
            events = [e for e in browser_draws if e["panel"] == index]
            browser_report["panels"][index]["sameHost"] = host_video_age(events, browser_report["hostTimeOriginMs"])
            browser_report["panels"][index].update(
                confirmed_pixels(events, images_by_id, browser_report["activeSeconds"]))
        changes[index] = audit.changes
        video[index].update(distinct_images=len(audit.seen), distinct_hz=len(audit.seen) / ws_active_s,
                            mbps=sum(map(len, images)) * 8e-6 / ws_active_s)
        check(changes[index] > 0, f"Static video for panel {index}")
        panels[index] = len(packets) / span
    # Only compare matching exposures. Report incomplete sets too, even
    # when each camera independently meets its rate target.
    skew = [(max(group.values()) - min(group.values())) / 1e6
            for group in arrivals_by_capture.values() if len(group) == 3]
    synchronization = dict(complete=len(skew), incomplete=len(arrivals_by_capture) - len(skew),
                           p95_skew_ms=float(np.percentile(skew, 95)) if skew else None)
    report = dict(check=check_mode, https=True, mode=mode, task=client.task, switched=switch,
                  ros_window_s=ros_span, client_window_s=span, pose_hz=step_hz, source_steps=source["steps"],
                  ros_active_s=ros_active_s, client_active_s=ws_active_s,
                  ros_active_hz=ros_active, panel_active_hz=ws_active,
                  requested_hz=camera_hz, ros_camera_hz=camera_rates, ready_to_client=transport,
                  follower_hz=joint_hz, state_hz=len(client.state_times) / span, panel_hz=panels,
                  packet_gaps=timing, panel_changes=changes, controller_target_hz=client.rate,
                  panel_target_hz=target, video=video, synchronization=synchronization,
                  joint_motion=motion.tolist(), vessel_rise_m=max(heights) - heights[0],
                  controller_hz=input_hz, browser=browser_report,
                  triangles=mesh["triangles"], result=client.status["message"])
    report.update(renderer=source["renderer"], viewer=source["viewer"], jpeg_quality=source["jpeg_quality"],
                  jpeg_mbps=source["jpeg_mbps"])
    if "physics_steps" in source:
        physics_hz = step_hz * source["physics_steps"] / source["steps"]
        report.update(physics_steps=source["physics_steps"], physics_dt=source["physics_dt"],
                      physics_hz=physics_hz, active_realtime_factor=physics_hz * source["physics_dt"])
    if budget is not None:
        report["p95_video_limit_ms"] = budget
    if mode == "teleop":
        check(set(rest) == {"leader", "follower"} and all(p.shape == (14,) for p in rest.values()),
              "Missing paired pre-grip feedback for the two arms")
        report["initial_joints"] = {side: pose.tolist() for side, pose in rest.items()}
        check(np.allclose(rest["follower"], 0, atol=1e-5) and
              np.allclose(rest["leader"], rest["follower"], rtol=0, atol=1e-6),
              f"Expected closed, aligned arms at rest, got {rest}")
    print("EHSBench VR check", json.dumps(report, sort_keys=True), flush=True)
    if label := os.environ.get("VR_SAVE_FRAMES"):
        from vr_record import save_frames

        output = save_frames(".cache/vr-check", label, client.panels, cameras, report, read_stamp,
                             draws=browser_draws, grip=(commands, positions) if check_mode == "latency" else None)
        print(f"Saved original WebSocket camera frames to {output}", flush=True)
    if "physics_steps" in source:
        check(source["physics_steps"] == 8 * source["steps"] and math.isclose(source["physics_dt"], 1/240, rel_tol=1e-6),
              "Expected exactly eight 1/240 s physics substeps per new pose")
    check(min(joint_hz, step_hz) > 29.0, "Follower did not sustain the paced 30 Hz control rate")
    check(report["state_hz"] > 45, "Fewer than 45 state packets per second")
    check(report["controller_hz"] >= 0.95 * client.rate, "Simulated controller input fell behind")
    check(min(ros_active.values()) > camera_hz - .6, f"Expected four ROS streams at {camera_hz:g} Hz")
    check(set(panels) == {0, 1, 2} and min(ws_active.values()) >= target - max(0.5, 2 / ws_active_s),
          f"Expected three active {target:g} Hz panels")
    check(all(v["repeats"] == 0 and "p95_age_ms" in v for v in video.values()),
          "Duplicate, out-of-order or unstamped images")
    if browser_report:
        check(browser_report["task"] == client.task and browser_report["state"] == "result",
              "Browser ended on a different task or before the result")
        check(browser_report["xrFps"] >= .95 * client.rate, "Browser scene fell behind")
        check_browser_video(browser_report, target, p95_ms=budget, same_host=True)
    if mode == "demo":
        check("DEMO: TASK COMPLETE" in report["result"], "The simulated robot did not complete its task")
        if task.startswith("lift_"):
            check(report["vessel_rise_m"] >= 0.15, "The vessel did not rise during the lift")
    elif check_mode == "latency":
        check(np.all(motion[:, 6] > .004), "The thumbstick pulses must move both grippers")
    elif gesture:
        if check_mode == "visual":
            samples = browser_report["alignment"]["observations"]
            check(len(samples) >= 4 and samples[0]["error"] > 10 and
                  all(s["error"] < 2 for s in samples[-3:]) and
                  len({s["sequence"] for s in samples}) == len(samples),
                  "Wrist images did not correct the virtual tracking error")
        check(report["vessel_rise_m"] >= 0.15 and "TASK COMPLETE" in report["result"]
              and motion[1, :6].max() > 0.1 and motion[1, 6] > 0.01,
              "Right controller did not grasp and lift the tube in teleoperation mode")
    else:
        check(video[0]["streams"] == 2 and video[0]["switches"] == 2 * cycles and
              all(video[i]["streams"] == 1 for i in (1, 2)), f"Expected {cycles} top-side-top camera cycles")
        if browser_report:
            check(browser_report["panels"][0]["switches"] == 2 * cycles,
                  "Browser missed an external camera switch")
        check(np.all(motion[:, :6].max(axis=1) > 0.01) and np.all(motion[:, 6] > 0.005),
              "Both arms and grippers must move")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else float(os.environ.get("CAMERA_HZ", "30")))
