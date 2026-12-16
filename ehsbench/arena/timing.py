"""Timing summaries for a single simulation with a fixed control period."""

from __future__ import annotations

import numpy as np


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
