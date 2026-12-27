"""Capture, encoding and launcher defaults. No Isaac or GPU required."""

import argparse
import io
import sys

import numpy as np
from PIL import Image
import pytest

from ehsbench.vr_cameras import CameraEncoder, JpegBudget, encode
from ehsbench.vr_follower import add_camera_args, check_camera_args


@pytest.mark.parametrize("pillow", [False, True])
def test_camera_encoders_keep_orientation_color_and_each_tile(monkeypatch, pillow):
    if pillow:
        monkeypatch.setitem(sys.modules, "cv2", None)
    else:
        cv2 = pytest.importorskip("cv2")
        threads = cv2.getNumThreads()
    # Reproduce RGB(A) annotators and a vertically inverted OpenGL BGRA readback.
    rgba = np.random.default_rng(88).integers(0, 256, (96, 128, 4), dtype=np.uint8)
    gl_pixels = np.ascontiguousarray(rgba[::-1, :, [2, 1, 0, 3]])

    def split(atlas):
        return {str(i): atlas[y:y + 48, x:x + 64] for i, (x, y) in enumerate(((0, 48), (64, 48), (0, 0), (64, 0)))}

    reference = encode(split(rgba[:, :, :3]), 80)
    encoder = CameraEncoder(80)
    try:
        rtx = encoder(split(rgba))
        stage = encoder(split(gl_pixels[::-1]), bgra=True)
        # Reuse the input buffer immediately. Previous results must remain owned.
        gl_pixels.fill(0)
        assert set(stage) == set(rtx) == set(reference)
        for name in reference:
            expected = np.asarray(Image.open(io.BytesIO(reference[name])), dtype=float)
            for result in (stage[name], rtx[name]):
                actual = np.asarray(Image.open(io.BytesIO(result)), dtype=float)
                assert actual.shape == (48, 64, 3)
                # Allow different local JPEG library builds and SIMD rounding.
                assert np.abs(actual - expected).mean() < 2.
    finally:
        encoder.close()
        if not pillow:
            cv2.setNumThreads(threads)


def test_payload_estimate_covers_both_wrists_and_either_fixed_view():
    budget = JpegBudget(80, 1000)
    images = dict(top=b"t" * 400, side=b"s" * 350, right_wrist=b"r" * 280, left_wrist=b"l" * 320)
    assert budget.observe(images) is images and budget.quality == 80
    images["side"] *= 2
    budget.observe(images)
    assert budget.quality == 68
    for _ in range(100):
        budget.observe(images)
    assert budget.quality == 40
    budget.observe(dict(top=b"t" * 980))
    assert budget.quality == 40
    budget.observe(dict(top=b"t" * 800))
    assert budget.quality == 41
    for _ in range(100):
        budget.observe(dict(top=b"t" * 800))
    assert budget.quality == 80
    low = JpegBudget(30, 10)
    low.observe(images)
    assert low.quality == 30


@pytest.mark.parametrize("pillow", [False, True])
def test_jpeg_budget_changes_the_next_set_once_and_preserves_resolution(monkeypatch, pillow):
    if pillow:
        monkeypatch.setitem(sys.modules, "cv2", None)
    else:
        cv = pytest.importorskip("cv2")
        threads = cv.getNumThreads()
    budget = JpegBudget(82, 12000)
    images = {name: np.random.default_rng(i).integers(0, 256, (96, 128, 4), dtype=np.uint8)
              for i, name in enumerate(("top", "left_wrist", "right_wrist", "side"))}
    auto, fixed = CameraEncoder(budget), CameraEncoder(82)
    try:
        first = auto(images)
        reference = fixed(images)
        for k in images:
            # Different Huffman tables must decode to exactly the same RGB.
            np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(first[k]))),
                                          np.asarray(Image.open(io.BytesIO(reference[k]))))
        assert budget.quality == 66
        second = auto(images)
        assert all(len(second[k]) < len(first[k]) for k in images)
        assert all(Image.open(io.BytesIO(buf)).size == (128, 96) for buf in second.values())
        assert fixed(images) == reference
    finally:
        fixed.close()
        auto.close()
        if not pillow:
            cv.setNumThreads(threads)


def test_camera_options_match_control_rate_and_preserve_explicit_overrides():
    parser = argparse.ArgumentParser()
    add_camera_args(parser)
    args = parser.parse_args([])
    assert args.renderer == "stage" and args.camera_hz == 30 and args.jpeg_quality == 80
    assert args.jpeg_mbps == 0 and parser.parse_args(["--jpeg-mbps", "10.5"]).jpeg_mbps == 10.5
    assert set(args.cameras) == {"top", "left_wrist", "right_wrist", "side"}
    args = parser.parse_args(["--renderer", "isaac", "--camera-hz", "8", "--jpeg-quality", "91"])
    check_camera_args(parser, args)
    assert args.renderer == "isaac" and args.camera_hz == 8 and args.jpeg_quality == 91
    check_camera_args(parser, parser.parse_args(["--camera-hz", "0"]))
    assert not args.rtx_tiled
    check_camera_args(parser, parser.parse_args(["--renderer", "isaac-worker", "--rtx-tiled"]))
    gpu = ["--rtx-cuda-pci", "0000:82:00.0"]
    check_camera_args(parser, parser.parse_args(["--renderer", "isaac-worker", "--render-device", "1", *gpu]))
    for invalid in (["--rtx-tiled"], ["--renderer", "isaac", "--rtx-tiled"], ["--cameras", "top", "top"],
                    gpu, ["--renderer", "isaac-worker", *gpu], ["--renderer", "isaac", "--render-device", "0", *gpu]):
        with pytest.raises(SystemExit):
            check_camera_args(parser, parser.parse_args(invalid))
    for option, invalid in (("--camera-hz", ("-1", "nan", "inf")), ("--jpeg-quality", ("0", "101")),
                            ("--jpeg-mbps", ("-5", "nan", "inf"))):
        for value in invalid:
            with pytest.raises(SystemExit):
                check_camera_args(parser, parser.parse_args([option, value]))


def test_docker_check_uses_isolated_network_external_cache_and_named_browser_target(tmp_path):
    """Use a fake docker executable. No images, NVIDIA services or GPU needed."""
    import os
    from pathlib import Path
    import shutil
    import subprocess

    launchers = tmp_path / "tools/realtime"
    launchers.mkdir(parents=True)
    for name in ("vr-docker.sh", "runtime-cache.sh", "integrations.sh"):
        shutil.copy(Path(__file__).parents[1] / "tools/realtime" / name, launchers / name)
    for rel in ("cache/vr-python/.ready", "v/vr_leader_bench/vr/stage.py", "v/vr_leader_bench/ros/video.py",
                "m/mrrobo/embodiments/ehsbench_oracle.py"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    docker.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + ":" + os.environ["PATH"], VRLB=str(tmp_path / "v"),
               MRROBO=str(tmp_path / "m"), EHSBENCH_HOST_CACHE=str(tmp_path / "cache"), OMNI_KIT_ACCEPT_EULA="YES",
               VR_CONTAINER_NAME="vr-probe")
    args = ["--check", "lift", "--camera-hz", "24", "--stream-fps", "20", "--jpeg-quality", "82"]
    command = [str(launchers / "vr-docker.sh"), *args]
    stale = subprocess.run(command, env=env, capture_output=True, text=True)
    assert stale.returncode == 2 and "--require-follower" in stale.stderr and not stale.stdout
    (tmp_path / "v/vr_leader_bench/ros/leader.py").write_text('parser.add_argument("--require-follower")')
    result = subprocess.run(command, check=True, env=env, capture_output=True, text=True).stdout.splitlines()
    assert result[result.index("--network") + 1] == "bridge" and "--publish" not in result
    assert result[result.index("--name") + 1] == "vr-probe"
    assert "VR_STALL_MS" in result and "VR_VISUAL_BIAS_MM" in result
    assert (tmp_path / ".cache").is_dir() and f"{tmp_path}/cache:/work/ehsbench/.cache" in result
    assert result[-len(args):] == args
    bench = [command[0], "--video-bench", "--xr", "--rates", "8", "30"]
    cpu_env = dict(env, MRROBO="missing", OMNI_KIT_ACCEPT_EULA="", VR_BROWSER_CPUS="4,5,6,7")
    cpu = subprocess.run(bench, env=cpu_env, capture_output=True, text=True, check=True).stdout.splitlines()
    assert cpu[cpu.index("--network") + 1] == "none" and "--gpus" not in cpu
    assert "NVIDIA_VISIBLE_DEVICES=void" in cpu and "CUDA_VISIBLE_DEVICES=" in cpu
    assert cpu[cpu.index("--cpuset-cpus") + 1] == "4,5,6,7" and cpu[-5:] == bench[1:]
    (tmp_path / "cache/vr-check").mkdir()
    (tmp_path / "cache/vr-check/lift.zip").touch()
    replay = [command[0], "--replay-video", "lift", "--desktop"]
    env2 = dict(cpu_env, VR_LOCAL_PORT="18723")
    player = subprocess.run(replay, env=env2, capture_output=True, text=True, check=True).stdout.splitlines()
    assert "--gpus" not in player and "NVIDIA_VISIBLE_DEVICES=void" in player and "--read-only" in player
    assert f"{tmp_path}/cache/vr-check/lift.zip:/replay.zip:ro" in player
    assert player[-5:] == ["/vr_replay.py", "/replay.zip", "--port", "18723", "--desktop"]
    for name in ("missing", "../vr-check/lift"):
        bad = subprocess.run([command[0], "--replay-video", name], env=env2, capture_output=True, text=True)
        assert bad.returncode == 2 and not bad.stdout
    (tmp_path / "v/vr_leader_bench/ros/video.py").unlink()
    wrong = subprocess.run(command, env=env, capture_output=True, text=True)
    assert wrong.returncode == 2 and "VRLB" in wrong.stderr and not wrong.stdout
    policy = subprocess.run([command[0], "--check-policy", "trace.npz"], env=dict(env, VRLB="missing"),
                            capture_output=True, text=True, check=True).stdout.splitlines()
    assert "--gpus" not in policy and policy[-1] == "trace.npz"


def test_downlink_recovery_times_new_exposures_and_counts_old_arrivals():
    from ehsbench.arena.timing import video_recovery

    # Every browser time is relative to 1000 ms. The downlink pause spans
    # host times 1100 to 1300. One old frame and one mid-pause capture
    # arrive before the first genuinely new exposure.
    rows = [dict(panel=p, capture=stamp, arrived=at, confirmed=at + 8 + p)
            for p in range(3) for stamp, at in ((1050, 80), (1083, 304), (1280, 317), (1310, 338))]
    stats = video_recovery(rows, 1000, 1100, 200)
    assert stats["panels"] == [dict(first_completion_ms=12 + p, first_new_exposure_ms=46 + p,
                                     completion_gap_ms=224, pre_pause_images_shown=1) for p in range(3)]
    with pytest.raises(ValueError, match="panel 2"):
        video_recovery(rows[:-1], 1000, 1100, 200)


def test_renderer_profile_only_replays_distinct_poses_after_live_delivery():
    from ehsbench.arena.benchmark_vr import check_images, profile_camera_worker
    from ehsbench.vr_cameras import LatestFrames

    inputs = []
    live = []

    def draw(pose):
        i = pose["body"][0]
        inputs.append(i)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        image[16:144, i:i + 100] = 255
        return encode({"top": image}, 80)

    poses = [{"body": [x, 0, 0]} for x in (2, 20, 2, 50, 100, 100)]
    worker = LatestFrames(draw)
    try:
        worker.set_sink(lambda frames, *_: live.append(frames))
        worker.submit(poses[0])
        worker.drain()
        report = profile_camera_worker(worker, poses, limit=100)
        assert len(live) == 1 and inputs == [2, 2, 20, 50, 100]
        assert report["sets"] == 4 and report["frame_changes"] == {"top": 3}
        assert report["p95_ms"] > 0 and report["sets_per_second"] > 0
        with pytest.raises(ValueError, match="different poses"):
            profile_camera_worker(worker, poses[:1], limit=100)
        # A JPEG comment changes bytes without changing one pixel.
        jpeg = live[0]["top"]
        tagged = {"top": jpeg[:2] + b"\xff\xfe\x00\x05abc" + jpeg[2:]}
        assert check_images([live[0], tagged]) == {"top": 0}
        from ehsbench.arena.benchmark_vr import audit_images

        audit = audit_images([live[0], tagged, draw(poses[1]), live[0]])["top"]
        assert audit.changes == 2 and audit.count == 4 and len(audit.seen) == 2
    finally:
        worker.close()


def test_active_camera_window_is_independent_of_drops_and_terminal_hold():
    from ehsbench.arena.timing import active_camera_span

    source = {"first_ms": 15000, "end_ms": 25000, "steps": 300}
    # An observer was connected throughout, including a frozen last 600 ms.
    seconds = active_camera_span(10.6, 25600, source)
    assert seconds == 10
    assert 300 / seconds == 30 and 280 / seconds == 28  # missing exposures are not excused
    assert active_camera_span(8.6, 25600, source) == 8  # viewer connected two seconds late
    assert active_camera_span(5, 23000, source) == 5
    with pytest.raises(ValueError):
        active_camera_span(1, 30000, source)


def test_frame_archive_preserves_exact_received_bytes_and_cannot_replace_a_file(tmp_path):
    import csv
    import json
    from types import SimpleNamespace
    import zipfile

    from tools.realtime.vr_record import save_frames

    def stamp(data):
        return SimpleNamespace(stream=data[0], sequence=98, delivery=4, captured_ns=11111, ready_ns=22222,
                               received_ns=33333, forwarded_ns=44444)

    panels = {1: [(0., 55555, b"JPEG")], 0: [(0., 55556, b"EXIF")]}
    args = panels, {"left_wrist": [(22222, (ord("J"), 98))]}, {"task": "lift_tube"}, stamp
    path = save_frames(tmp_path, "test-1", *args)
    with zipfile.ZipFile(path) as archive:
        rows = list(csv.DictReader(archive.read("index.csv").decode().splitlines()))
        assert [archive.read(r["path"]) for r in rows] == [b"EXIF", b"JPEG"]
        assert rows[1]["camera"] == "left_wrist" and rows[1]["client_received_ns"] == "55555"
        assert json.loads(archive.read("metrics.json")) == {"task": "lift_tube"}
        assert "browser.csv" not in archive.namelist()
        assert "gripper.csv" not in archive.namelist()
    # A browser may receive an exposure the separate observer missed.
    event = dict(panel=1, stream=74, sequence=99, delivery=5, capture=123401.5, clockOffset=123300.,
                 arrived=106.5, decoded=110., drawn=116., confirmed=127.25, refresh=17, predictedDisplay=122.)
    path = save_frames(tmp_path, "browser", *args, draws=[event], grip=([(400, .03)], [(460, .029)]))
    with zipfile.ZipFile(path) as archive:
        assert list(csv.reader(archive.read("gripper.csv").decode().splitlines()))[1:] == [
            ["command", "400", "0.03"], ["measured", "460", "0.029"],
        ]
        rows = list(csv.DictReader(archive.read("browser.csv").decode().splitlines()))
        assert len(rows) == 1 and rows[0]["sequence"] == "99"
        assert rows[0]["refresh"] == "17"
        assert float(rows[0]["predicted_age_ms"]) == 20.5
        assert [float(rows[0][s + "_age_ms"]) for s in ("arrival", "decoded", "draw", "confirmed")] == [
            5, 8.5, 14.5, 25.75,
        ]
    with pytest.raises(FileExistsError):
        save_frames(tmp_path, "test-1", *args)
    with pytest.raises(ValueError):
        save_frames(tmp_path, "../other", *args)


def test_confirmed_images_count_only_matched_distinct_pixels_across_switches():
    from ehsbench.arena.timing import confirmed_pixels

    frames = [dict(stream=stream, sequence=seq) for stream, seq in [(1, 9), (1, 10), (2, 10), (2, 11)]]
    images = {(1, 9): b"A", (1, 10): b"A", (2, 10): b"B", (1, 11): b"C"}
    assert confirmed_pixels(frames, images, 2.) == dict(
        matchedImages=3, unmatchedImages=1, distinctImages=2, distinctFps=1.)
    assert confirmed_pixels([], {}, 0)["distinctFps"] is None


def test_local_webgl_age_is_independent_of_asymmetric_clock_probes():
    from ehsbench.arena.timing import host_video_age

    # The page origin is shared with Isaac. An artificial 20 ms offset
    # error on the second packet must not hide a slow render.
    events = [dict(capture=1100., clockOffset=1000., arrived=106., drawn=115., confirmed=125.),
              dict(capture=1133., clockOffset=980., arrived=178., drawn=193., confirmed=210.)]
    timing = host_video_age(events, 1000.)
    assert timing["samples"] == 2
    assert timing["maxCaptureToFenceMs"] == 77.
    assert timing["maxCaptureToDrawMs"] == 60. and timing["maxArrivalMs"] == 45.
    assert timing["minClockBiasMs"] == -20. and timing["maxClockBiasMs"] == 0.
    assert host_video_age([], 1000.) == {}


def test_grip_response_uses_the_first_wrist_exposure_after_observed_motion():
    from ehsbench.arena.timing import grip_response

    commands = [(970, .03), (990, .03), (1010, .02995), (1030, .029)]
    positions = [(960, .03), (993, .03), (1026, .02995), (1059, .029)]
    frames = [dict(drawn=now - 900 + 21, confirmed=now - 900 + 33,
                   clockOffset=900, capture=now, sequence=i) for i, now in enumerate((996, 1029, 1062, 1095))]
    response = grip_response(100, frames, commands, positions)
    assert response == dict(threshold_mm=.1, sequence=2, command_ms=30, movement_ms=59, capture_ms=62,
                            draw_ms=83, confirmed_ms=95)
    with pytest.raises(ValueError, match="wrist"):
        grip_response(100, frames[:2], commands, positions)
    with pytest.raises(ValueError, match="baseline"):
        grip_response(100, frames, [], positions)


def test_multiple_grip_trials_use_separate_baselines_and_clock_offsets():
    from ehsbench.arena.timing import grip_trials

    commands, positions, frames = [], [], []
    for i, (t, offset) in enumerate(((100, 900), (1250, 905))):
        for rows, delta in ((commands, 10), (positions, 57)):
            rows.extend((t + offset + d, q) for d, q in ((-70, .03), (-30, .03), (delta, .029)))
        frames.append(dict(clockOffset=offset, drawn=t + 84, confirmed=t + 98,
                           capture=t + offset + 63, sequence=i))
    trials = grip_trials([100, 1250], frames, commands, positions)
    assert trials["count"] == 2
    assert [r["onset_ms"] for r in trials["events"]] == [1000, 2155]
    assert all(r["baseline_span_mm"] == 0 for r in trials["events"])
    assert [r["sequence"] for r in trials["events"]] == [0, 1]
    assert [trials["intervals"][k]["median"] for k in
            ("command_ms", "movement_ms", "capture_ms", "draw_ms", "confirmed_ms")] == [10, 57, 63, 84, 98]
    # A shared-host time origin keeps all stages independent of a slow
    # return packet. A 5 ms error in the second probe must be observable.
    second = grip_trials([100, 1250], frames, commands, positions, time_origin_ms=900)["events"][1]
    assert [second[k] for k in ("onset_ms", "command_ms", "movement_ms", "capture_ms",
                                "draw_ms", "confirmed_ms")] == [2150, 15, 62, 68, 84, 98]
    # Never use a later pulse to hide an unmeasured response.
    with pytest.raises(ValueError, match="Missing confirmed"):
        grip_trials([100, 1250], frames[1:], commands, positions)
    with pytest.raises(ValueError, match="separate"):
        grip_trials([100, 100], frames, commands, positions)


@pytest.mark.parametrize("slow", [False, True])
def test_wrist_pixels_validate_both_tips_on_a_confirmed_exposure(tmp_path, slow):
    from types import SimpleNamespace
    from tools.realtime.vr_record import save_frames
    from tools.realtime.vr_wrist import measure

    images, packets, draws = {}, [], []
    # A camera translation alone moves both edges to the right. Only the
    # last image shows the two finger edges moving toward one another.
    for i, (left, right) in enumerate([(0, 0)] * 4 + [(5, 5), (3, -4)]):
        x = np.full((480, 640), 240, dtype=np.uint8)
        x[420:, :100 + left] = x[420:, 520 + right:] = 12
        x[:16, :16] = 20 * i
        buf = io.BytesIO()
        Image.fromarray(x).save(buf, format="JPEG", quality=80)
        data = buf.getvalue()
        t = 540 + 125 * i if slow else 900 + 33 * i
        images[data] = SimpleNamespace(stream=8, sequence=i, delivery=i, captured_ns=int(t * 1e6),
                                       ready_ns=0, received_ns=0, forwarded_ns=0)
        packets.append((None, 0, data))
        draws.append(dict(stream=8, panel=2, sequence=i, delivery=i, capture=t, clockOffset=880,
                          arrived=t - 890, decoded=t - 886, drawn=t - 876, confirmed=t - 865))
    trials = dict(clock="host", events=[dict(onset_ms=1000, sequence=4)])
    if slow:
        trials.update(period_s=2.019, pixel_baseline_ms=500)
    report = dict(check="latency", renderer="stage", task="lift_tube",
                  browser=dict(hostTimeOriginMs=900), packet_gaps=dict(grip_trials=trials))
    path = save_frames(tmp_path, "test", {2: packets}, {}, report, images.get, draws=draws)
    event, = measure(path)["events"]
    assert event["sequence"] == 5 and event["sequence_delta"] == 1
    assert event["inward_px"] == [3, 4]
    onset_to_capture = 165 if slow else 65
    assert event["capture_ms"] == onset_to_capture
    assert event["draw_ms"] == onset_to_capture + 24 and event["confirmed_ms"] == onset_to_capture + 35
    missing = save_frames(tmp_path, "missing", {2: packets[:4] + packets[5:]}, {}, report, images.get, draws=draws)
    with pytest.raises(ValueError, match="Missing observer"):
        measure(missing)


@pytest.mark.parametrize(("cycles", "rate"), [(1, 72), (10, 90)])
def test_simulated_headset_repeats_camera_switches_without_releasing_arms(cycles, rate):
    pytest.importorskip("rclpy")
    pytest.importorskip("vr_leader_bench")
    from tools.realtime.check_vr import Client

    client = Client("https://127.0.0.1:1", "teleop", "open_tube", cycles=cycles)
    transitions = 0
    pressed = False
    for t in np.arange(0., 6 * cycles + 1., 1 / rate):
        hands = client.hands(t)
        for hand in hands.values():
            assert hand["squeeze"] == (.5 < t < 6 * cycles + 1)
            assert not hand["b"]["stick"]
        current = hands["right"]["b"]["b"]
        transitions += int(current and not pressed)
        pressed = current
    assert transitions == 2 * cycles
    assert client.hands(6 * cycles + 2)["right"]["b"]["stick"]
