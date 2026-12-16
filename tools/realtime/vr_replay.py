"""Play a --save-frames archive once through the real camera page, without ROS or a GPU."""

import argparse
import csv
import io
import time
from bisect import bisect_right
from pathlib import Path
from zipfile import ZipFile


def exposures(archive):
    """Join only simultaneous panels. The observer can connect halfway through a set."""
    by_time = {}
    seen = set()
    with archive.open("index.csv") as index:
        for row in csv.DictReader(io.TextIOWrapper(index, encoding="utf8", newline="")):
            capture, panel = int(row["captured_ns"]), int(row["panel"])
            identity = int(row["stream"]), int(row["sequence"])
            group = by_time.setdefault(capture, {})
            if panel not in (0, 1, 2) or capture <= 0 or panel in group or identity in seen:
                raise ValueError("Invalid timestamp, panel or repeated exposure")
            seen.add(identity)
            group[panel] = row
    complete = {t: [views[i] for i in range(3)] for t, views in sorted(by_time.items()) if len(views) == 3}
    if len(complete) < 2:
        raise ValueError("Expected a recording of simultaneous external and wrist cameras")
    return complete, len(by_time) - len(complete)


def publish(link, archive, rows):
    """Keep the encoded pixels, stream, sequence and delivery. Give playback its own clock."""
    from vr_leader_bench.vr.video import FrameStamp, read_stamp, stamp_jpeg

    start = time.time_ns()
    images = []
    for row in rows:
        data = archive.read(row["path"])
        tag = read_stamp(data)
        if tag is None or any(getattr(tag, k) != int(row[k]) for k in ("stream", "sequence", "delivery", "captured_ns")):
            raise ValueError(f"JPEG metadata disagrees with index for {row['path']}")
        images.append((tag, data))
    ready = time.time_ns()
    for panel, (tag, jpeg) in enumerate(images):
        stamp = FrameStamp(tag.stream, tag.sequence, start, ready, forwarded_ns=time.time_ns(), delivery=tag.delivery)
        link.publish_camera(stamp_jpeg(jpeg, stamp), panel)


def run(link, archive, *, desktop=False):
    import mujoco

    from vr_leader_bench.vr.scene import Placement, SceneExport

    groups, incomplete = exposures(archive)
    times = list(groups)
    duration = (times[-1] - times[0]) / 1e9
    print(f"Recording contains {len(times)} full sets over {duration:.2f} s. Skipping {incomplete} incomplete sets.")
    # An empty scene supplies the normal camera panel, status and controls.
    # No robot, ROS node, scene meshes or external controller are needed.
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    data = mujoco.MjData(model)
    placement = Placement((-.5, 0., 0.), (1., 0., 0.), (.9, 0., 1.6), 1.1)
    scene = SceneExport(model, data, [], placement, "Recorded camera playback")
    link.set_scene(scene)

    def status(phase, elapsed, message):
        link.publish_state(scene.pack_state(data, []))
        link.publish_status(dict(scene=link.scene_id, state=phase, mode="demo", task="video_replay",
                                 prompt="Recorded camera playback", message=[message], recording=False,
                                 elapsed=elapsed, limit=duration, saved=0, speed=None, score=None, color="white"))

    def watching():
        return link.connected if desktop else link.operating

    status("ready", 0, "Open the page" if desktop else "Enter VR to start")
    link.start()
    print("Replay only. No live robot or physics. Timing starts when the host reads each set.")
    print("Open " + link.addresses[0] + "timing for playback with timing reports.")
    print("Open " + link.addresses[0] + "cameras for playback without diagnostics.", flush=True)
    while not watching():
        link.publish_state(scene.pack_state(data, []))
        time.sleep(.05)
    # Let the connected page finish entering XR before the first set.
    for _ in range(20):
        if not watching():
            return
        link.publish_state(scene.pack_state(data, []))
        time.sleep(.05)

    start = time.monotonic_ns()
    cursor = sent = 0
    while cursor < len(times) and watching():
        due = times[0] + time.monotonic_ns() - start
        if due < times[cursor]:
            time.sleep(min(.05, (times[cursor] - due) / 1e9))
            continue
        # A late host drops expired sets instead of trying to catch up in bursts.
        index = bisect_right(times, due, lo=cursor) - 1
        if not sent or index // 3 != (cursor - 1) // 3:
            status("running", (times[index] - times[0]) / 1e9, "Replay only. Controller input is ignored.")
        publish(link, archive, groups[times[index]])
        cursor = index + 1
        sent += 1
    print(f"Replayed {sent} sets. Skipped {cursor - sent} late. Left {len(times) - cursor} unplayed.", flush=True)
    if watching():
        time.sleep(.1)
        status("result", duration, "Replay complete")
        time.sleep(1)


def main():
    from vr_leader_bench.vr.server import VrLink

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--port", type=int, default=8442)
    parser.add_argument("--desktop", action="store_true", help="Start on browser connection without waiting for XR")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a valid loopback port")
    link = VrLink("127.0.0.1", 0, args.port, tls=False)
    try:
        with ZipFile(args.archive) as archive:
            run(link, archive, desktop=args.desktop)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()


if __name__ == "__main__":
    main()
