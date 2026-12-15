"""
Phase 2C.1 acceptance tests: closed-loop MILP-DES, zero-noise, 20 flights.

These tests intentionally stop at Phase 2C.1 scope. No noise, Monte Carlo,
100-flight runs, KPI reports, charts or UI packaging are exercised here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
from data.generate_synthetic import generate_aircraft_data
from models.closed_loop import run_closed_loop_zero_noise
from models.des_simulator import run_epoch
from models.milp_solver import verify_rolling_schedule


def _df(rows):
    return pd.DataFrame(rows)


def _tiny_crossing_df():
    return _df([
        {
            "id": "X1", "recat": "D", "operation": "ARR", "runway": "25R",
            "earliest": 0, "target": 80, "latest": 1000, "weight": 1.0,
        },
        {
            "id": "X2", "recat": "D", "operation": "ARR", "runway": "25R",
            "earliest": 0, "target": 200, "latest": 1200, "weight": 1.0,
        },
        {
            "id": "X3", "recat": "D", "operation": "DEP", "runway": "25L",
            "earliest": 0, "target": 260, "latest": 1400, "weight": 1.0,
        },
    ])


def test_01_zero_noise_one_epoch_segment():
    df = generate_aircraft_data(n=20, seed=42)
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=300, lookahead_horizon=900,
        rolling_step=300, time_limit=3, max_epochs=1,
    )

    assert len(result.epoch_results) == 1
    ep0 = result.epoch_results[0]
    assert ep0.epoch_result.flight_events
    assert ep0.epoch_result.sim_time == ep0.next_epoch
    for event in ep0.epoch_result.flight_events:
        assert abs(event.actual_start - event.scheduled_start) <= 0.5
    for rwy in ("25R", "25L"):
        events = [e for e in ep0.epoch_result.flight_events if e.runway == rwy]
        if events:
            last = max(events, key=lambda e: e.actual_start)
            rb = ep0.boundary_after.runway_boundary(rwy)
            assert rb.last_flight_id == last.flight_id
            assert rb.last_actual_start == last.actual_start
            assert rb.runway_release_time == last.actual_end


def test_02_zero_noise_multi_epoch_executes_monotonically():
    df = generate_aircraft_data(n=20, seed=42)
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=300, lookahead_horizon=900,
        rolling_step=300, time_limit=3,
    )

    assert not result.violations, result.violations
    assert len(result.final_schedule) == 20
    assert len(result.epoch_results) >= 2
    executed_counts = [len(ep.executed_ids) for ep in result.epoch_results]
    assert executed_counts == sorted(executed_counts)
    for prev, curr in zip(result.epoch_results, result.epoch_results[1:]):
        assert not (set(prev.executed_ids) & set(curr.planned_ids))


def test_03_freeze_horizon_locks_committed_times():
    df = generate_aircraft_data(n=20, seed=43)
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=300, lookahead_horizon=1200,
        rolling_step=300, time_limit=3,
    )

    seen: dict[str, float] = {}
    for ep in result.epoch_results:
        for fid in ep.committed_ids:
            rows = ep.planned_schedule[ep.planned_schedule["id"] == fid]
            if len(rows) == 0:
                continue
            t = float(rows.iloc[0]["scheduled_time"])
            if fid in seen:
                assert abs(seen[fid] - t) <= 0.5
            else:
                seen[fid] = t
        for fid in ep.planned_ids:
            assert fid not in ep.boundary_before.executed_flight_ids
            assert fid not in ep.committed_ids
            assert float(df.loc[df["id"] == fid, "target"].iloc[0]) < ep.lookahead_end


def test_04_future_gating_until_lookahead():
    df = _df([
        {"id": "F1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 20, "latest": 1000, "weight": 1.0},
        {"id": "F2", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 0, "target": 160, "latest": 1000, "weight": 1.0},
        {"id": "F3", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 1300, "latest": 2000, "weight": 1.0},
    ])
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=200, lookahead_horizon=500,
        rolling_step=200, time_limit=3,
    )

    assert "F3" in result.epoch_results[0].future_ids
    assert "F3" not in result.epoch_results[0].planned_ids
    assert any("F3" in ep.planned_ids for ep in result.epoch_results[1:])


def test_05_operation_crossing_epoch_boundary_is_locked():
    old_rot = cfg.ROT_MEAN["D"]
    cfg.ROT_MEAN["D"] = 180
    try:
        df = _tiny_crossing_df()
        result = run_closed_loop_zero_noise(
            df, freeze_horizon=100, lookahead_horizon=500,
            rolling_step=100, time_limit=3,
        )
    finally:
        cfg.ROT_MEAN["D"] = old_rot

    first = result.epoch_results[0].epoch_result.flight_events[0]
    assert first.actual_start < result.epoch_results[0].next_epoch < first.actual_end
    assert first.flight_id not in result.epoch_results[1].planned_ids
    rb = result.epoch_results[0].boundary_after.runway_boundary(first.runway)
    assert rb.runway_release_time > result.epoch_results[0].next_epoch


def test_06_flight_integrity_exactly_once():
    df = generate_aircraft_data(n=20, seed=44)
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=300, lookahead_horizon=900,
        rolling_step=300, time_limit=3,
    )

    assert sorted(result.final_schedule["id"]) == sorted(df["id"])
    event_ids = [e.flight_id for e in result.actual_events]
    assert len(event_ids) == len(set(event_ids)) == 20


def test_07_global_feasibility_on_actual_schedule():
    df = generate_aircraft_data(n=20, seed=45)
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=300, lookahead_horizon=900,
        rolling_step=300, time_limit=3,
    )

    assert not result.violations, result.violations
    assert verify_rolling_schedule(result.final_schedule, df) == []


def test_08_e2e_20_zero_noise_no_deadlock():
    df = generate_aircraft_data(n=20, seed=42)
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=300, lookahead_horizon=900,
        rolling_step=300, time_limit=3,
    )

    assert result.validation_result["ok"], result.validation_result
    assert result.run_metadata["mode"] == "zero_noise"
    assert result.run_metadata["n_epochs"] == len(result.epoch_results)
    assert len(result.actual_events) == 20
    for event in result.actual_events:
        assert event.actual_start >= event.scheduled_start - 0.5


def test_09_regression_imports_and_segment_api():
    df = _tiny_crossing_df()
    schedule = _df([
        {"id": "X1", "recat": "D", "operation": "ARR", "runway": "25R",
         "target": 80, "scheduled_time": 80, "delay": 0},
        {"id": "X2", "recat": "D", "operation": "ARR", "runway": "25R",
         "target": 200, "scheduled_time": 200, "delay": 0},
    ])
    epoch = run_epoch(
        schedule, until=150, current_time=0, source_df=df,
        deterministic_rot=True,
    )

    assert [e.flight_id for e in epoch.flight_events] == ["X1"]
    assert epoch.executed_flights == ["X1"]
    assert epoch.actual_start["X1"] == 80
    assert epoch.actual_end["X1"] == 80 + cfg.ROT_MEAN["D"]


def run_all():
    tests = [
        test_01_zero_noise_one_epoch_segment,
        test_02_zero_noise_multi_epoch_executes_monotonically,
        test_03_freeze_horizon_locks_committed_times,
        test_04_future_gating_until_lookahead,
        test_05_operation_crossing_epoch_boundary_is_locked,
        test_06_flight_integrity_exactly_once,
        test_07_global_feasibility_on_actual_schedule,
        test_08_e2e_20_zero_noise_no_deadlock,
        test_09_regression_imports_and_segment_api,
    ]
    passed = 0
    for test in tests:
        test()
        print(f"{test.__name__}: PASS")
        passed += 1
    print(f"\nPhase 2C.1: {passed}/{len(tests)} PASS")


if __name__ == "__main__":
    run_all()
