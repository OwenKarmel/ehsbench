"""Check visible finger movement in a saved EHSBench --check latency archive.

Run python tools/realtime/vr_wrist.py pulse90.zip > pulse90-pixels.json
Requires NumPy and Pillow. Calibrated only for the fixed, home-pose right
wrist of the virtual two-arm lift_tube fixture and its stage renderer.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


def fingertips(jpeg):
    """Inner dark finger edges in a strip of 12 rows near the lower corners.

    The two tips move in opposite directions. A translation of the whole image
    cannot make both edges pass their respective thresholds.
    """
    with Image.open(io.BytesIO(jpeg)) as image:
        if image.size != (640, 480):
            raise ValueError("Expected the full calibrated camera")
        dark = np.asarray(image.convert("L"))[446:458] < 65
    left, right = dark[:, :220], dark[:, 480:]
    valid = left.any(axis=1) & right.any(axis=1)
    if valid.sum() < 8:
        raise ValueError("Fingertips not visible at the expected positions")
    return np.array([np.median(219 - left[valid, ::-1].argmax(axis=1)),
                     np.median(480 + right[valid].argmax(axis=1))])


def visible_response(rows, archive, onset, cutoff=1, *, baseline_ms=300):
    views = [(t - onset, name, row) for t, name, row in rows if onset - baseline_ms <= t < onset + 500]
    if any(name is None for _, name, _ in views):
        raise ValueError("Missing observer JPEG for a confirmed wrist frame in the trial")
    baseline = [fingertips(archive.read(name)) for dt, name, _ in views if dt < 0]
    if len(baseline) < 3:
        raise ValueError("Fewer than three confirmed wrist images during the baseline")
    center = np.median(baseline, axis=0)
    span = np.ptp(baseline, axis=0)
    if np.any(span >= cutoff):
        raise ValueError(f"Fingertips still moving during baseline: {span.tolist()} px")
    for dt, name, row in views:
        if dt < 0:
            continue
        motion = (fingertips(archive.read(name)) - center) * [1, -1]
        if np.all(motion >= cutoff):
            # Both the probe's onset and JPEG capture use the same host.
            # Undo any offset error from asymmetric WebSocket delays.
            bias = float(row["clock_bias_ms"])
            return dict(sequence=int(row["sequence"]), frame=name, baseline_px=center.tolist(),
                        range_px=span.tolist(), inward_px=motion.tolist(), capture_ms=dt,
                        draw_ms=dt + float(row["draw_age_ms"]) - bias,
                        confirmed_ms=dt + float(row["confirmed_age_ms"]) - bias)
    raise ValueError("Did not see both fingertips close within 500 ms")


def measure(path):
    with ZipFile(path) as z:
        report = json.loads(z.read("metrics.json"))
        if (report["check"], report["renderer"], report["task"]) != ("latency", "stage", "lift_tube"):
            raise ValueError("Use --check latency --renderer stage --task lift_tube --save-frames NAME")
        trials = report["packet_gaps"]["grip_trials"]
        pulses = trials["events"]
        if not pulses or trials.get("clock") != "host":
            raise ValueError("Expected gripper pulses measured with the local browser time origin")
        # The original 1.719 s pulse train had a shorter settled interval.
        baseline_ms = trials.get("pixel_baseline_ms", 300)

        def wrist(name):
            for row in csv.DictReader(io.StringIO(z.read(name).decode())):
                if row["panel"] == "2":
                    yield (row["stream"], row["sequence"]), row

        names = {}
        for key, row in wrist("index.csv"):
            if key in names:
                raise ValueError("Duplicate right wrist exposure in the observer archive")
            names[key] = row["path"]
        # Reject missing or duplicate evidence. Both measurements below
        # refer to the exact same stream and exposure as the WebGL fence.
        rows = [(float(row["capture_ms"]), names.get(key), row) for key, row in wrist("browser.csv")]
        if any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
            raise ValueError("Expected strictly increasing right wrist exposure times")
        events = []
        for i, pulse in enumerate(pulses):
            event = visible_response(rows, z, pulse["onset_ms"], baseline_ms=baseline_ms)
            event.update(index=i, sequence_delta=event["sequence"] - pulse["sequence"])
            events.append(event)
        intervals = {}
        for key in ("capture_ms", "draw_ms", "confirmed_ms"):
            values = [event[key] for event in events]
            stats = np.percentile(values, [0, 50, 95, 100]).tolist()
            intervals[key] = dict(zip(("min", "median", "p95", "max"), stats))
    return dict(archive=Path(path).name, samples=len(events), pixel_baseline_ms=baseline_ms,
                interval_ms=intervals, events=events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(measure(parser.parse_args().archive), indent=2, allow_nan=False))
