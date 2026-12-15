"""
Phase 2C.2 acceptance tests: controlled deterministic disturbance feedback.

Scope is deliberately narrow: one-shot flight-id delay, actual DES boundary,
and MILP re-optimization. Random noise, Monte Carlo, 100-flight scale,
charts, exports and UI work are outside this phase.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
from models.closed_loop import run_closed_loop_zero_noise
from models.milp_solver import verify_rolling_schedule


def _df(rows):
    return pd.DataFrame(rows)


def _reopt_case():
    return _df([
        {"id": "F1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 10, "latest": 1000, "weight": 1.0},
        {"id": "F2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 120, "target": 120, "latest": 1000, "weight": 1.0},
        {"id": "F3", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 240, "target": 240, "latest": 1200, "weight": 1.0},
        {"id": "F4", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 360, "target": 360, "latest": 1400, "weight": 1.0},
    ])


def _committed_case():
    return _df([
        {"id": "F1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 10, "latest": 1000, "weight": 1.0},
        {"id": "F2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 120, "latest": 1000, "weight": 1.0},
        {"id": "F3", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 240, "target": 240, "latest": 1200, "weight": 1.0},
    ])


def _twenty_case():
    rows = _reopt_case().to_dict("records")
    for k in range(5, 21):
        op = "DEP" if k % 2 else "ARR"
        runway = "25L" if op == "DEP" else "25R"
        target = 500 + (k - 5) * 120
        rows.append({
            "id": f"F{k}", "recat": "D", "operation": op,
            "runway": runway, "earliest": target, "target": target,
            "latest": target + 1000, "weight": 1.0,
        })
    return _df(rows)


def _run_reopt():
    return run_closed_loop_zero_noise(
        _reopt_case(),
        freeze_horizon=100,
        lookahead_horizon=500,
        rolling_step=100,
        time_limit=3,
        disturbance_profile={"F1": 60},
    )


def test_01_zero_noise_regression_has_no_disturbance_changes():
    df = _reopt_case()
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=100, lookahead_horizon=500,
        rolling_step=100, time_limit=3,
    )

    assert not result.violations, result.violations
    assert not result.disturbance_applied
    assert result.disturbed_flight_ids == tuple()
    assert result.changed_flight_ids == tuple()
    assert result.n_reschedules == 0
    for event in result.actual_events:
        assert abs(event.actual_start - event.scheduled_start) <= 0.5


def test_02_disturbance_applies_once_to_selected_flight():
    result = _run_reopt()
    events = {e.flight_id: e for e in result.actual_events}

    assert result.disturbed_flight_ids == ("F1",)
    assert events["F1"].disturbance_delay == 60
    assert events["F1"].actual_start == events["F1"].scheduled_start + 60
    assert [e.flight_id for e in result.actual_events].count("F1") == 1
    for fid, event in events.items():
        if fid != "F1":
            assert event.disturbance_delay == 0


def test_03_actual_boundary_reflects_disturbed_event():
    result = _run_reopt()
    ep0 = result.epoch_results[0]
    rb_before = ep0.boundary_before.runway_boundary("25R")
    rb_after = ep0.boundary_after.runway_boundary("25R")

    assert rb_before.is_empty()
    assert rb_after.last_flight_id == "F1"
    assert rb_after.last_actual_start == 60
    assert rb_after.runway_release_time == 60 + cfg.ROT_MEAN["D"]
    assert rb_after.runway_release_time != 0 + cfg.ROT_MEAN["D"]


def test_04_solver_receives_actual_boundary_next_epoch():
    result = _run_reopt()
    ep0, ep1 = result.epoch_results[0], result.epoch_results[1]
    after = ep0.boundary_after.runway_boundary("25R")
    before = ep1.boundary_before.runway_boundary("25R")
    f2_time = float(ep1.planned_schedule.loc[
        ep1.planned_schedule["id"] == "F2", "scheduled_time"
    ].iloc[0])

    assert before == after
    assert before.last_actual_start == 60
    assert f2_time >= before.last_actual_start + 80


def test_05_planned_flight_is_reoptimized_legally():
    result = _run_reopt()
    ep0, ep1 = result.epoch_results[0], result.epoch_results[1]
    f2_before = float(ep0.planned_schedule.loc[
        ep0.planned_schedule["id"] == "F2", "scheduled_time"
    ].iloc[0])
    f2_after = float(ep1.planned_schedule.loc[
        ep1.planned_schedule["id"] == "F2", "scheduled_time"
    ].iloc[0])

    assert f2_before == 120
    assert f2_after == 140
    assert "F2" in ep1.changed_flight_ids
    assert "F2" not in ep0.executed_ids
    assert "F2" not in ep0.committed_ids
    assert not verify_rolling_schedule(result.final_schedule, _reopt_case())


def test_06_executed_history_is_immutable():
    result = _run_reopt()
    f1_events = [e for e in result.actual_events if e.flight_id == "F1"]

    assert len(f1_events) == 1
    assert f1_events[0].actual_start == 60
    assert f1_events[0].actual_end == 110
    for ep in result.epoch_results[1:]:
        assert "F1" not in ep.planned_ids
        assert "F1" not in set(ep.planned_schedule["id"])


def test_07_committed_plan_is_not_silently_reoptimized():
    df = _committed_case()
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=100, lookahead_horizon=500,
        rolling_step=200, time_limit=3, disturbance_profile={"F1": 60},
    )
    f2 = result.final_schedule[result.final_schedule["id"] == "F2"].iloc[0]

    assert not result.violations, result.violations
    assert f2["planned_start"] == 80
    assert f2["actual_start"] == 140
    assert f2["disturbance_delay"] == 0
    assert "F2" not in result.changed_flight_ids


def test_08_global_feasibility_with_disturbance():
    df = _reopt_case()
    result = _run_reopt()

    assert not result.violations, result.violations
    assert len(result.final_schedule) == len(df)
    assert len(result.final_schedule["id"]) == len(set(result.final_schedule["id"]))
    assert sorted(result.final_schedule["id"]) == sorted(df["id"])
    assert verify_rolling_schedule(result.final_schedule, df) == []


def test_09_e2e_20_flights_with_disturbance():
    df = _twenty_case()
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=100, lookahead_horizon=500,
        rolling_step=100, time_limit=3, disturbance_profile={"F1": 60},
    )

    assert len(result.final_schedule) == 20
    assert not result.violations, result.violations
    assert result.validation_result["ok"], result.validation_result
    assert result.n_reschedules >= 1
    assert "F2" in result.changed_flight_ids
    assert result.run_metadata["n_epochs"] == len(result.epoch_results)


def test_10_result_contains_disturbance_trace_fields():
    result = _run_reopt()
    ep0, ep1 = result.epoch_results[0], result.epoch_results[1]

    assert result.disturbance_applied
    assert result.planned_vs_actual["F1"] == (0.0, 60.0)
    assert ep0.disturbance_applied
    assert ep0.disturbed_flight_ids == ("F1",)
    assert ep0.planned_vs_actual["F1"] == (0.0, 60.0)
    assert ep1.changed_flight_ids == ("F2",)
    assert result.solver_logs.loc[1, "changed_flight_ids"] == ("F2",)


def run_all():
    tests = [
        test_01_zero_noise_regression_has_no_disturbance_changes,
        test_02_disturbance_applies_once_to_selected_flight,
        test_03_actual_boundary_reflects_disturbed_event,
        test_04_solver_receives_actual_boundary_next_epoch,
        test_05_planned_flight_is_reoptimized_legally,
        test_06_executed_history_is_immutable,
        test_07_committed_plan_is_not_silently_reoptimized,
        test_08_global_feasibility_with_disturbance,
        test_09_e2e_20_flights_with_disturbance,
        test_10_result_contains_disturbance_trace_fields,
    ]
    passed = 0
    for test in tests:
        test()
        print(f"{test.__name__}: PASS")
        passed += 1
    print(f"\nPhase 2C.2: {passed}/{len(tests)} PASS")


if __name__ == "__main__":
    run_all()
