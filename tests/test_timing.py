"""Averages and accumulated lateness answer different questions for a live controller."""

import pytest

from ehsbench.arena.timing import tick_metrics


def test_idle_time_does_not_pay_for_a_later_burst():
    m = tick_metrics([0.01, 0.01, 0.14, 0.13, 0.08, 0.13], 0.1)
    assert m["mean_ms"] < 100
    assert m["max_ms"] == 140
    assert m["over_budget"] == 3
    assert m["max_backlog_ms"] == pytest.approx(80)
    assert m["backlog_tick"] == 6


def test_fast_ticks_recover_from_lateness():
    m = tick_metrics([0.15, 0.02, 0.12], 0.1)
    assert m["max_backlog_ms"] == pytest.approx(50)
    assert m["backlog_tick"] == 1
    assert tick_metrics([0.05, 0.1], 0.1)["backlog_tick"] is None


@pytest.mark.parametrize("ticks, period", [([], 1), ([1], 0), ([float("nan")], 1), ([-1], 1), ([[2]], 1)])
def test_invalid_timing(ticks, period):
    with pytest.raises(ValueError):
        tick_metrics(ticks, period)
