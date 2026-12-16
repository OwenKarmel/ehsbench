"""Save a local simulation check's original received images after timing."""

import csv
import io
import json
from pathlib import Path
import re
import zipfile


def save_frames(directory, label, panels, cameras, report, read_stamp, *, draws=None, grip=None):
    """Write once. No re-encoding, hand pose trace or live recording hook."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", label):
        raise ValueError("Choose a short filename without path components")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{label}.zip"
    names = {stream: name for name, records in cameras.items() for _, (stream, _) in records}
    index = io.StringIO()
    writer = csv.writer(index)
    writer.writerow(("path", "panel", "camera", "stream", "sequence", "delivery", "captured_ns", "ready_ns",
                     "leader_received_ns", "forwarded_ns", "client_received_ns", "bytes"))
    with zipfile.ZipFile(output, mode="x", compression=zipfile.ZIP_STORED) as archive:
        for panel, frames in sorted(panels.items()):
            for i, (_, end, jpeg) in enumerate(frames):
                tag = read_stamp(jpeg)
                path = f"panel{panel}/{i:06d}.jpg"
                archive.writestr(path, jpeg)
                writer.writerow((path, panel, names.get(tag.stream, ""), tag.stream, tag.sequence, tag.delivery,
                                 tag.captured_ns, tag.ready_ns, tag.received_ns, tag.forwarded_ns, end, len(jpeg)))
        archive.writestr("index.csv", index.getvalue())
        if draws is not None:
            # The browser and the protocol observer are independent clients.
            # Preserve unmatched exposures on both sides. Compare by camera
            # stream and source sequence, never by position in the archive.
            trace = io.StringIO()
            rows = csv.writer(trace)
            origin = report.get("browser", {}).get("hostTimeOriginMs")
            rows.writerow(("panel", "stream", "sequence", "delivery", "capture_ms",
                           "arrival_age_ms", "decoded_age_ms", "draw_age_ms", "confirmed_age_ms", "clock_bias_ms",
                           "refresh", "predicted_age_ms"))
            for frame in draws:
                capture = frame["capture"] - frame["clockOffset"]
                prediction = frame.get("predictedDisplay")
                ages = [round(frame[k] - capture, 4) for k in ("arrived", "decoded", "drawn", "confirmed")]
                rows.writerow((frame["panel"], frame["stream"], frame["sequence"], frame["delivery"],
                               frame["capture"], *ages, None if origin is None else round(frame["clockOffset"] - origin, 4),
                               frame.get("refresh"), None if prediction is None else round(prediction - capture, 4)))
            archive.writestr("browser.csv", trace.getvalue())
        if grip is not None:
            # Only the virtual pulse test provides this signal. Keep the
            # original ROS timestamps for the two different sampling rates.
            trace = io.StringIO()
            rows = csv.writer(trace)
            rows.writerow(("source", "stamp_ms", "right_gripper_m"))
            for source, samples in zip(("command", "measured"), grip, strict=True):
                rows.writerows((source, stamp, gap) for stamp, gap in samples)
            archive.writestr("gripper.csv", trace.getvalue())
        archive.writestr("metrics.json", json.dumps(report, sort_keys=True, indent=2))
    return output
