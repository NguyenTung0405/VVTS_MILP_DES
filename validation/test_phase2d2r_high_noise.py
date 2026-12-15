"""
Phase 2D.2R regression tests for high-noise rolling MILP failures.

Scope: diagnose and lock the COMMITTED-under-disturbance fix only. No Phase
2D.3 chart/export/GUI work is introduced here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
import models.closed_loop as closed_loop
from models.closed_loop import run_closed_loop_zero_noise
from models.experiment_runner import (
    NOISE_PROFILES,
    RollingConfig,
    _disturbance_maps,
    generate_disturbances,
    run_monte_carlo,
)
from models.milp_solver import verify_rolling_schedule
from validation.test_phase2c_disturbance import _df, _twenty_case
from validation.test_phase2d2_monte_carlo import POLICIES, _small_config


PREFIX_HIGH_SNAPSHOTS = {
    100: (
        ("F1", 10.274, 17.898), ("F10", 68.426, 20.44),
        ("F11", 16.159, 25.71), ("F12", 66.044, 22.05),
        ("F13", 67.352, 26.043), ("F14", 112.289, 8.885),
        ("F15", 46.416, 32.542), ("F16", 4.861, 18.256),
        ("F17", 24.326, 14.802), ("F18", 59.243, 0.0),
        ("F19", 15.226, 0.945), ("F2", 38.067, 8.112),
        ("F20", 90.453, 8.968), ("F3", 96.411, 10.938),
        ("F4", 53.142, 15.398), ("F5", 45.346, 3.728),
        ("F6", 55.041, 18.839), ("F7", 52.135, 21.214),
        ("F8", 20.423, 12.024), ("F9", 25.153, 0.0),
    ),
    101: (
        ("F1", 21.295, 0.0), ("F10", 63.099, 22.443),
        ("F11", 35.709, 18.673), ("F12", 96.312, 25.608),
        ("F13", 66.229, 21.877), ("F14", 19.093, 24.64),
        ("F15", 0.0, 11.679), ("F16", 31.881, 0.0),
        ("F17", 41.69, 31.435), ("F18", 34.796, 2.924),
        ("F19", 42.268, 23.539), ("F2", 50.797, 14.973),
        ("F20", 2.723, 20.01), ("F3", 59.572, 28.413),
        ("F4", 89.672, 21.886), ("F5", 0.0, 0.646),
        ("F6", 12.061, 17.949), ("F7", 21.383, 28.095),
        ("F8", 52.316, 18.648), ("F9", 67.515, 18.402),
    ),
    102: (
        ("F1", 63.772, 36.643), ("F10", 73.666, 4.198),
        ("F11", 27.19, 23.612), ("F12", 43.682, 26.925),
        ("F13", 0.0, 36.129), ("F14", 101.549, 0.518),
        ("F15", 36.121, 8.964), ("F16", 33.93, 24.958),
        ("F17", 30.409, 6.11), ("F18", 67.711, 29.062),
        ("F19", 33.356, 18.603), ("F2", 3.32, 25.793),
        ("F20", 116.72, 21.864), ("F3", 45.521, 0.0),
        ("F4", 37.724, 0.0), ("F5", 71.296, 34.094),
        ("F6", 90.331, 17.512), ("F7", 62.579, 8.838),
        ("F8", 54.402, 18.126), ("F9", 46.813, 0.0),
    ),
}


def _snapshot_tuple(df: pd.DataFrame, seed: int) -> tuple[tuple[str, float, float], ...]:
    disturbances = generate_disturbances(df, NOISE_PROFILES["high"], seed)
    return tuple((d.flight_id, d.eta_delta, d.rot_delta) for d in disturbances)


def _run_high_seed(seed: int):
    df = _twenty_case()
    disturbances = generate_disturbances(df, NOISE_PROFILES["high"], seed)
    eta, rot = _disturbance_maps(disturbances)
    config = _small_config()
    return run_closed_loop_zero_noise(
        df,
        freeze_horizon=config.freeze_horizon,
        lookahead_horizon=config.lookahead_horizon,
        rolling_step=config.rolling_step,
        time_limit=config.time_limit,
        max_epochs=config.max_epochs,
        disturbance_profile=eta,
        rot_delta_profile=rot,
    )


def _ids(events):
    return [event.flight_id for event in events]


def test_01_prefix_disturbance_snapshots_do_not_change():
    df = _twenty_case()
    for seed, expected in PREFIX_HIGH_SNAPSHOTS.items():
        assert _snapshot_tuple(df, seed) == expected


def test_02_three_reproduced_high_noise_seeds_complete():
    expected_ids = set(_twenty_case()["id"])
    for seed in (100, 101, 102):
        result = _run_high_seed(seed)
        assert result.success, (seed, result.termination_reason, result.violations)
        assert result.termination_reason is None
        assert result.violations == tuple()
        assert set(_ids(result.actual_events)) == expected_ids
        assert len(_ids(result.actual_events)) == len(set(_ids(result.actual_events)))


def test_03_committed_delayed_flight_keeps_planned_time():
    result = _run_high_seed(100)
    events = {event.flight_id: event for event in result.actual_events}
    f3 = events["F3"]

    assert f3.scheduled_start == 240.0
    assert f3.disturbance_delay == 96.411
    assert f3.actual_start == 336.411
    assert f3.actual_rot == 50.0 + 10.938
    assert f3.actual_end == f3.actual_start + f3.actual_rot


def test_04_synthetic_committed_delay_executes_before_replanning_followers():
    df = _df([
        {"id": "A1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 1000, "weight": 1.0},
        {"id": "A2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 80, "target": 80, "latest": 1000, "weight": 1.0},
        {"id": "D1", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 160, "target": 160, "latest": 1200, "weight": 1.0},
    ])
    result = run_closed_loop_zero_noise(
        df,
        freeze_horizon=100,
        lookahead_horizon=500,
        rolling_step=100,
        time_limit=3,
        max_epochs=20,
        disturbance_profile={"A2": 90},
    )
    events = {event.flight_id: event for event in result.actual_events}

    assert result.success, result.violations
    assert events["A2"].scheduled_start == 80.0
    assert events["A2"].actual_start == 170.0
    assert events["D1"].actual_start >= events["A2"].actual_start
    assert result.violations == tuple()


def test_05_rot_release_crossing_epoch_boundary_is_preserved():
    df = _df([
        {"id": "A1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 90, "target": 90, "latest": 1000, "weight": 1.0},
        {"id": "A2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 120, "target": 120, "latest": 1200, "weight": 1.0},
    ])
    result = run_closed_loop_zero_noise(
        df,
        freeze_horizon=100,
        lookahead_horizon=500,
        rolling_step=100,
        time_limit=3,
        max_epochs=20,
        rot_delta_profile={"A1": 80},
    )
    events = {event.flight_id: event for event in result.actual_events}

    assert result.success, result.violations
    assert events["A1"].actual_start < 100
    assert events["A1"].actual_end > 100
    assert events["A2"].actual_start >= events["A1"].actual_end


def test_06_disturbance_is_applied_once_across_epochs():
    result = _run_high_seed(102)
    by_id = {event.flight_id: event for event in result.actual_events}

    for seed_fid, eta_delta, rot_delta in PREFIX_HIGH_SNAPSHOTS[102]:
        event = by_id[seed_fid]
        assert event.disturbance_delay == eta_delta
        assert event.rot_delta == rot_delta
    assert len(result.disturbed_flight_ids) == len(set(result.disturbed_flight_ids))


def test_07_zero_low_medium_and_full_smoke_regression():
    result = run_monte_carlo(
        _twenty_case(),
        POLICIES,
        ["zero", "low", "medium", "high"],
        n_replications=3,
        base_seed=100,
        rolling_config=_small_config(),
        dataset="twenty",
    )
    assert result.success
    assert result.status == "completed"
    assert len(result.raw_results) == 48
    assert int((~result.raw_results["success"]).sum()) == 0
    assert int(result.raw_results["violation_count"].sum()) == 0


def test_08_medium_100_flight_regression():
    df = pd.DataFrame([
        {
            "id": f"F{i:03d}",
            "recat": "D",
            "operation": "DEP" if i % 2 else "ARR",
            "runway": "25L" if i % 2 else "25R",
            "earliest": i * 120,
            "target": i * 120,
            "latest": i * 120 + 1000,
            "weight": 1.0,
        }
        for i in range(100)
    ])
    result = run_monte_carlo(
        df,
        POLICIES,
        ["medium"],
        n_replications=2,
        base_seed=100,
        rolling_config=RollingConfig(
            freeze_horizon=100,
            lookahead_horizon=500,
            rolling_step=100,
            time_limit=1,
            max_epochs=180,
        ),
        dataset="hundred",
    )
    assert result.success
    assert len(result.raw_results) == 8
    assert int((~result.raw_results["success"]).sum()) == 0
    assert int(result.raw_results["violation_count"].sum()) == 0


def test_09_global_verifier_uses_actual_timeline():
    result = _run_high_seed(100)
    assert verify_rolling_schedule(result.final_schedule, _twenty_case()) == []
    for prev, curr in zip(result.epoch_results, result.epoch_results[1:]):
        assert prev.boundary_after == curr.boundary_before


def test_10_overdue_committed_is_caught_up_and_removed_from_solver(monkeypatch):
    calls = []
    original_get_schedule = closed_loop.get_schedule

    def spy_get_schedule(wdf, policy, **kwargs):
        fixed = kwargs.get("fixed_schedule")
        calls.append({
            "wdf_ids": tuple(sorted(wdf["id"])),
            "fixed_ids": tuple(sorted(fixed["id"])) if fixed is not None and len(fixed) else tuple(),
        })
        return original_get_schedule(wdf, policy, **kwargs)

    monkeypatch.setattr(closed_loop, "get_schedule", spy_get_schedule)
    df = _df([
        {"id": "A1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 1000, "weight": 1.0},
        {"id": "A2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 80, "target": 80, "latest": 1000, "weight": 1.0},
        {"id": "D1", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 160, "target": 160, "latest": 1200, "weight": 1.0},
    ])
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=100, lookahead_horizon=500,
        rolling_step=100, time_limit=3, max_epochs=20,
        disturbance_profile={"A2": 90},
    )
    events = {event.flight_id: event for event in result.actual_events}

    assert result.success, result.violations
    assert events["A2"].scheduled_start == 80.0
    assert events["A2"].actual_start == 170.0
    assert _ids(result.actual_events).count("A2") == 1
    assert events["A2"].disturbance_delay == 90
    assert any("D1" in call["wdf_ids"] and "A2" not in call["wdf_ids"] for call in calls[1:])
    assert all("A2" not in call["fixed_ids"] for call in calls[1:])


def test_11_two_overdue_committed_same_runway_catch_up_in_order():
    df = _df([
        {"id": "A1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 1000, "weight": 1.0},
        {"id": "A2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 80, "target": 80, "latest": 1000, "weight": 1.0},
        {"id": "A3", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 160, "target": 160, "latest": 1200, "weight": 1.0},
    ])
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=250, lookahead_horizon=500,
        rolling_step=100, time_limit=3, max_epochs=20,
        disturbance_profile={"A2": 130, "A3": 130},
    )
    events = {event.flight_id: event for event in result.actual_events}
    same_sep = max(cfg.RECAT_SAME_RWY[("D", "D")], cfg.ROT_MEAN["D"])

    assert result.success, result.violations
    assert events["A2"].actual_start == 210.0
    assert events["A3"].actual_start == 290.0
    assert events["A3"].actual_start >= events["A2"].actual_start + same_sep
    assert _ids(result.actual_events).count("A2") == 1
    assert _ids(result.actual_events).count("A3") == 1


def test_12_overdue_committed_cross_runway_separation_is_honored():
    df = _df([
        {"id": "A1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 1000, "weight": 1.0},
        {"id": "A2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 80, "target": 80, "latest": 1000, "weight": 1.0},
        {"id": "D1", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 160, "target": 160, "latest": 1200, "weight": 1.0},
    ])
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=250, lookahead_horizon=500,
        rolling_step=100, time_limit=3, max_epochs=20,
        disturbance_profile={"A2": 130, "D1": 60},
    )
    events = {event.flight_id: event for event in result.actual_events}

    assert result.success, result.violations
    assert events["A2"].actual_start == 210.0
    assert events["D1"].actual_start == 270.0
    assert events["D1"].actual_start >= events["A2"].actual_start + cfg.CROSS_RWY_SEP[("ARR", "DEP")]


def test_13_not_yet_due_committed_is_not_caught_up_early(monkeypatch):
    calls = []
    original_get_schedule = closed_loop.get_schedule

    def spy_get_schedule(wdf, policy, **kwargs):
        fixed = kwargs.get("fixed_schedule")
        calls.append({
            "wdf_ids": tuple(sorted(wdf["id"])),
            "fixed_ids": tuple(sorted(fixed["id"])) if fixed is not None and len(fixed) else tuple(),
        })
        return original_get_schedule(wdf, policy, **kwargs)

    monkeypatch.setattr(closed_loop, "get_schedule", spy_get_schedule)
    df = _df([
        {"id": "A1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 1000, "weight": 1.0},
        {"id": "A2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 160, "target": 160, "latest": 1200, "weight": 1.0},
    ])
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=200, lookahead_horizon=500,
        rolling_step=100, time_limit=3, max_epochs=20,
        disturbance_profile={"A2": 20},
    )
    events = {event.flight_id: event for event in result.actual_events}

    assert result.success, result.violations
    assert events["A2"].scheduled_start == 160.0
    assert events["A2"].actual_start == 180.0
    assert any("A2" in call["wdf_ids"] and "A2" in call["fixed_ids"] for call in calls[1:])


def test_14_catch_up_release_after_epoch_boundary_keeps_solver_feasible(monkeypatch):
    calls = []
    original_get_schedule = closed_loop.get_schedule

    def spy_get_schedule(wdf, policy, **kwargs):
        boundary = kwargs.get("boundary")
        rb = boundary.runway_boundary("25R") if boundary is not None else None
        calls.append({
            "current_time": boundary.current_time if boundary is not None else None,
            "last_actual_start": rb.last_actual_start if rb and not rb.is_empty() else None,
            "runway_release_time": rb.runway_release_time if rb and not rb.is_empty() else None,
            "wdf_ids": tuple(sorted(wdf["id"])),
        })
        return original_get_schedule(wdf, policy, **kwargs)

    monkeypatch.setattr(closed_loop, "get_schedule", spy_get_schedule)
    df = _df([
        {"id": "A1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 1000, "weight": 1.0},
        {"id": "A2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 80, "target": 80, "latest": 1000, "weight": 1.0},
        {"id": "A3", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 240, "target": 240, "latest": 1400, "weight": 1.0},
    ])
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=100, lookahead_horizon=500,
        rolling_step=100, time_limit=3, max_epochs=20,
        disturbance_profile={"A2": 90},
        rot_delta_profile={"A2": 100},
    )
    events = {event.flight_id: event for event in result.actual_events}

    assert result.success, result.violations
    assert events["A2"].actual_start == 170.0
    assert events["A2"].actual_end == 320.0
    assert events["A3"].actual_start >= events["A2"].actual_end
    future_boundary_calls = [
        call for call in calls
        if "A3" in call["wdf_ids"] and call["last_actual_start"] == 170.0
    ]
    assert future_boundary_calls
    assert future_boundary_calls[0]["current_time"] == 200.0
    assert future_boundary_calls[0]["runway_release_time"] == 320.0


def test_15_due_committed_at_epoch_boundary_is_actualized_before_solver():
    df = _df([
        {"id": "A1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 1000, "weight": 1.0},
        {"id": "A2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 100, "target": 100, "latest": 1000, "weight": 1.0},
        {"id": "D1", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 220, "target": 220, "latest": 1200, "weight": 1.0},
    ])
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=200, lookahead_horizon=500,
        rolling_step=100, time_limit=3, max_epochs=20,
        disturbance_profile={"A1": 60},
    )
    events = {event.flight_id: event for event in result.actual_events}

    assert result.success, result.violations
    assert events["A2"].scheduled_start == 100.0
    assert events["A2"].actual_start == 140.0
    assert events["A2"].actual_start >= events["A1"].actual_start + cfg.RECAT_SAME_RWY[("D", "D")]
    assert _ids(result.actual_events).count("A2") == 1
