"""Timing summaries for a single simulation with a fixed control period."""

from __future__ import annotations

import numpy as np


class CameraImages:
    """Offline validation. Count full decoded RGB images independently of JPEG tags."""

    def __init__(self, name):
        self.name = name
        self.seen = set()
        self.previous = None
        self.changes = self.count = 0

    def add(self, jpeg):
        import hashlib
        import io
        from PIL import Image

        from .. import rig

        with Image.open(io.BytesIO(jpeg)) as frame:
            if frame.size != rig.C270_RESOLUTION or frame.format != "JPEG":
                raise ValueError(f"Unexpected format for {self.name} at frame {self.count}")
            if np.std(np.asarray(frame.convert("L").resize((64, 48)))) < 1:
                raise ValueError(f"Blank camera image for {self.name} at frame {self.count}")
            pixels = frame if frame.mode == "RGB" else frame.convert("RGB")
            digest = hashlib.sha256(pixels.tobytes()).digest()
        self.seen.add(digest)
        if self.count and self.previous != digest:
            self.changes += 1
        self.count += 1
        self.previous = digest
        return digest


def confirmed_pixels(events, images, seconds):
    """Conservative count of distinct RGB images confirmed by the browser.

    The protocol observer can miss images the browser receives. Join by
    stream and sequence within one panel. Never count unknown pixels.
    """
    keys = {(frame["stream"], frame["sequence"]) for frame in events}
    known = keys.intersection(images)
    distinct = len({images[key] for key in known})
    return dict(matchedImages=len(known), unmatchedImages=len(keys) - len(known),
                distinctImages=distinct, distinctFps=distinct / seconds if seconds > 0 else None)


def host_video_age(events, time_origin_ms):
    """Independent timing for local simulation checks only.

    The simulated headset and the video producer share the same OS clock.
    Subtract the Unix capture timestamp from the page's absolute timestamp.
    Keep the headset's usual round-trip estimates for comparison.
    """
    if not events:
        return {}
    relative = np.array([frame["capture"] - time_origin_ms for frame in events])
    bias = np.array([frame["clockOffset"] - time_origin_ms for frame in events])
    result = dict(samples=len(events), minClockBiasMs=float(bias.min()), maxClockBiasMs=float(bias.max()))
    for stage, label in (("arrived", "Arrival"), ("drawn", "CaptureToDraw"), ("confirmed", "CaptureToFence")):
        age = np.array([frame[stage] for frame in events]) - relative
        result[f"p95{label}Ms"] = float(np.percentile(age, 95))
        result[f"max{label}Ms"] = float(age.max())
    return result


def video_recovery(events, origin_ms, start_ms, duration_ms):
    """Observed completions around a loopback downlink pause, on the shared host clock.

    Count only confirmed images. A picture taken during the interruption
    can still be current at recovery. Also time the first new exposure
    captured after traffic resumes, independently of any latency threshold.
    """
    end_ms = start_ms + duration_ms
    panels = []
    for index in range(3):
        rows = [e for e in events if e["panel"] == index]
        before = [e for e in rows if e["arrived"] + origin_ms < start_ms]
        after = [e for e in rows if e["arrived"] + origin_ms >= end_ms]
        fresh = next((e for e in after if e["capture"] >= end_ms), None)
        if not before or fresh is None:
            raise ValueError(f"No verified images spanning the downlink pause on panel {index}")
        panels.append(dict(first_completion_ms=after[0]["confirmed"] + origin_ms - end_ms,
                           first_new_exposure_ms=fresh["confirmed"] + origin_ms - end_ms,
                           completion_gap_ms=after[0]["confirmed"] - before[-1]["confirmed"],
                           pre_pause_images_shown=sum(e["capture"] < start_ms for e in after)))
    return dict(start_ms=start_ms, duration_ms=duration_ms, panels=panels)


def tick_metrics(intervals, period: float) -> dict:
    """Compute throughput statistics and how much work a fixed-rate input could queue.

    Each tick can start once its input arrives and the last one has finished.
    Early completion leaves the worker idle. That time cannot absorb a later
    burst of slow ticks. Actual paced deadlines also include wake-up delays.
    """
    costs = np.asarray(intervals, dtype=float)
    if (costs.ndim != 1 or not costs.size or not np.isfinite(costs).all() or np.any(costs < 0)
            or not np.isfinite(period) or period <= 0):
        raise ValueError("Expected finite tick durations and a positive control period")
    excess = np.cumsum(costs - period)
    backlog = excess - np.minimum.accumulate(np.r_[0.0, excess])[1:]
    worst = int(backlog.argmax())
    return dict(mean_ms=float(costs.mean() * 1000), p95_ms=float(np.percentile(costs, 95) * 1000),
                max_ms=float(costs.max() * 1000), over_budget=int(np.count_nonzero(costs > period)),
                max_backlog_ms=float(backlog[worst] * 1000), backlog_tick=worst + 1 if backlog[worst] else None)


def jpeg_delays(published, delivered):
    """Time unchanged JPEGs from ROS publication to local WebSocket receipt.

    Both timestamps are in nanoseconds on the same host's wall clock. A still
    camera can legitimately encode the same bytes repeatedly. Exclude those
    ambiguous matches on either side without trying to guess the frame index.
    """
    def unique(records):
        times = {}
        for stamp, jpeg in records:
            times[jpeg] = stamp if jpeg not in times else None
        return times

    sent = unique(published)
    received = unique(delivered)
    samples = []
    for jpeg, end in received.items():
        start = sent.get(jpeg)
        if start is None or end is None:
            continue
        if end < start:
            raise ValueError("Camera and WebSocket timestamps do not share a clock")
        samples.append((end - start) / 1e6)
    result = dict(matched=len(samples), excluded=len(delivered) - len(samples))
    if samples:
        result.update(median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)),
                      max_ms=max(samples))
    return result


def ros_camera_rates(counts, joint_samples, joint_hz):
    """Estimate rates for streams sampled in the same ROS running interval.

    There is one measurement per joint tick, including the first. Use the
    measured rate so time spent in late ticks counts against throughput.
    """
    if joint_samples < 2 or not np.isfinite(joint_hz) or joint_hz <= 0:
        raise ValueError("Need at least two observations at a positive joint rate")
    window = joint_samples / joint_hz
    return window, {name: count / window for name, count in counts.items()}


def active_camera_span(observed_s, end_ms, source):
    """Intersect an observer's interval with independently timed simulation steps.

    A follower can stop stepping before the result message, or a viewer can
    join after the first pose. Never use camera arrivals to truncate the
    measurement. Missing first, interior and last frames all count against it.
    """
    first = max(source["first_ms"], end_ms - observed_s * 1000)
    last = min(source["end_ms"], end_ms)
    if not np.isfinite([first, last]).all() or last <= first:
        raise ValueError("No common camera and observer interval")
    return (last - first) / 1000


def grip_response(stick, frames, commands, positions, *, time_origin_ms=None):
    """Time one right-stick onset in the simulated lift, in milliseconds.

    Stick, draw and confirmation share the page's monotonic clock. Compare
    the two ROS header times with the image stamp on the simulator clock.
    This measures the first new view after movement, without inferring motion
    from changing JPEG pixels or claiming a physical display measurement.
    """
    if stick is None or not frames:
        raise ValueError("Missing virtual right-stick or wrist image timing")
    start = stick + (time_origin_ms if time_origin_ms is not None else frames[0]["clockOffset"])

    def closure(rows):
        baseline = [gap for stamp, gap in rows if start - 300 <= stamp < start]
        if len(baseline) < 2:
            raise ValueError("Missing gripper baseline before the thumbstick moved")
        limit = np.median(baseline) - .0001
        return next((stamp for stamp, gap in rows if stamp >= start and gap <= limit), None)

    command, movement = closure(commands), closure(positions)
    if command is None or movement is None:
        raise ValueError("No measured 0.1 mm gripper response")
    view = next((frame for frame in frames if frame["capture"] >= movement), None)
    if view is None:
        raise ValueError("No confirmed wrist image after the gripper moved")
    return dict(threshold_mm=.1, sequence=view["sequence"], command_ms=command - start,
                movement_ms=movement - start, capture_ms=view["capture"] - start,
                draw_ms=view["drawn"] - stick, confirmed_ms=view["confirmed"] - stick)


def grip_trials(sticks, frames, commands, positions, *, time_origin_ms=None):
    """Measure every virtual right-stick closure without matching a later pulse."""
    if not sticks or any(b - a < 800 for a, b in zip(sticks, sticks[1:])):
        raise ValueError("Expected separate gripper trials with a settled baseline")
    events = []
    for stick in sticks:
        # The virtual headset shares the simulator host clock. With a
        # remote trace use the clock estimate nearest this onset instead.
        views = [frame for frame in frames if stick <= frame["confirmed"] < stick + 500]
        if not views:
            raise ValueError("Missing confirmed wrist images during a gripper trial")
        offset = time_origin_ms if time_origin_ms is not None else views[0]["clockOffset"]
        start = stick + offset
        end = start + 500
        trial = grip_response(stick, views, [(t, q) for t, q in commands if t < end],
                              [(t, q) for t, q in positions if t < end], time_origin_ms=offset)
        trial["onset_ms"] = start
        # A finger that is still reopening at onset would bias the next
        # response late. Report the spread over exactly the baseline used.
        trial["baseline_span_mm"] = float(1000 * np.ptp([q for t, q in positions if start - 300 <= t < start]))
        if trial["movement_ms"] < trial["command_ms"]:
            raise ValueError("Gripper moved before the measured command")
        events.append(trial)
    stats = {}
    for field in ("command_ms", "movement_ms", "capture_ms", "draw_ms", "confirmed_ms"):
        values = [sample[field] for sample in events]
        stats[field] = dict(zip(("min", "median", "p95", "max"), np.percentile(values, [0, 50, 95, 100])))
    return dict(count=len(events), intervals=stats, events=events,
                clock="host" if time_origin_ms is not None else "probe")
