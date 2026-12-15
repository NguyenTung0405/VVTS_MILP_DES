"""
Phase 2C.3 acceptance: closed-loop guards, 100-flight scale, structured result.

No random noise, Monte Carlo, KPI dashboard, exports or GUI are introduced here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import models.closed_loop as closed_loop
from models.closed_loop import run_closed_loop_zero_noise, verify_global_actual_schedule
from models.des_simulator import EpochResult
from validation.test_phase2c_disturbance import _twenty_case


def _hundred_case() -> pd.DataFrame:
    rows = []
    for k in range(1, 101):
        block = (k - 1) // 2
        op = "ARR" if block % 2 == 0 else "DEP"
        runway = "25R" if op == "ARR" else "25L"
        target = (k - 1) * 120
        rows.append({
            "id": f"F{k:03d}", "recat": "D", "operation": op,
            "runway": runway, "earliest": target, "target": target,
            "latest": target + 1000, "weight": 1.0,
        })
    return pd.DataFrame(rows)


def _run_100(disturbance_profile=None):
    return run_closed_loop_zero_noise(
        _hundred_case(),
        freeze_horizon=100,
        lookahead_horizon=600,
        rolling_step=120,
        time_limit=1,
        max_epochs=140,
        disturbance_profile=disturbance_profile or {},
    )


def _schedule_key(df: pd.DataFrame):
    cols = ["id", "scheduled_time", "actual_start", "actual_end"]
    return tuple(
        tuple(row[c] for c in cols)
        for _, row in df.sort_values("id")[cols].iterrows()
    )


def test_01_20_zero_noise_regression_structured_result():
    df = _twenty_case()
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=100, lookahead_horizon=500,
        rolling_step=100, time_limit=3,
    )

    assert result.success
    assert result.status == "completed"
    assert result.termination_reason is None
    assert not result.violations
    assert result.metrics_basic["n_flights"] == 20
    assert result.metrics_basic["n_executed"] == 20
    assert result.metrics_basic["violation_count"] == 0
    for event in result.actual_events:
        assert abs(event.actual_start - event.scheduled_start) <= 0.5


def test_02_20_disturbance_regression():
    df = _twenty_case()
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=100, lookahead_horizon=500,
        rolling_step=100, time_limit=3,
        disturbance_profile={"F1": 60},
    )

    assert result.success
    assert result.n_reschedules >= 1
    assert "F2" in result.changed_flight_ids
    assert result.disturbed_flight_ids == ("F1",)
    assert result.planned_vs_actual["F1"] == (0.0, 60.0)
    assert result.epoch_results[1].boundary_before == result.epoch_results[0].boundary_after
    assert [e.flight_id for e in result.actual_events].count("F1") == 1


def test_03_100_zero_noise_completes():
    result = _run_100()

    assert result.success, result.validation_result
    assert result.status == "completed"
    assert len(result.final_schedule) == 100
    assert result.metrics_basic["n_executed"] == 100
    assert result.metrics_basic["violation_count"] == 0
    assert result.metrics_basic["n_epochs"] <= 140
    assert result.metrics_basic["total_solve_time"] >= 0
    assert len(result.final_schedule["id"]) == len(set(result.final_schedule["id"]))


def test_04_100_controlled_disturbance_completes():
    result = _run_100({"F009": 120, "F049": 90})
    events = {e.flight_id: e for e in result.actual_events}

    assert result.success, result.validation_result
    assert len(result.final_schedule) == 100
    assert not result.violations
    assert result.n_reschedules >= 1
    assert set(result.disturbed_flight_ids) == {"F009", "F049"}
    assert events["F009"].actual_start == events["F009"].scheduled_start + 120
    assert events["F049"].actual_start == events["F049"].scheduled_start + 90
    assert result.metrics_basic["violation_count"] == 0


def test_05_reproducibility_and_no_cbc_artifacts():
    df = _hundred_case()
    kwargs = dict(
        freeze_horizon=100, lookahead_horizon=600, rolling_step=120,
        time_limit=1, max_epochs=140, disturbance_profile={"F009": 120, "F049": 90},
    )
    r1 = run_closed_loop_zero_noise(df, **kwargs)
    r2 = run_closed_loop_zero_noise(df, **kwargs)

    assert _schedule_key(r1.final_schedule) == _schedule_key(r2.final_schedule)
    assert r1.metrics_basic["n_epochs"] == r2.metrics_basic["n_epochs"]
    assert r1.changed_flight_ids == r2.changed_flight_ids
    assert r1.metrics_basic["violation_count"] == r2.metrics_basic["violation_count"]
    artifacts = []
    for pattern in ("*.mps", "*.mst", "*.sol", "VVTS_RWY_Schedule-pulp.*"):
        artifacts.extend(ROOT.glob(pattern))
    assert artifacts == []


def test_06_no_progress_guard(monkeypatch=None):
    def no_event_epoch(*args, **kwargs):
        return EpochResult(sim_time=float(kwargs.get("until", 0.0)))

    old_run_epoch = closed_loop.run_epoch
    if monkeypatch is not None:
        monkeypatch.setattr(closed_loop, "run_epoch", no_event_epoch)
    else:
        closed_loop.run_epoch = no_event_epoch
    try:
        result = run_closed_loop_zero_noise(
            _twenty_case().head(2), freeze_horizon=100, lookahead_horizon=500,
            rolling_step=100, time_limit=3, no_progress_epoch_limit=1,
        )
    finally:
        if monkeypatch is None:
            closed_loop.run_epoch = old_run_epoch

    assert not result.success
    assert result.status == "failed"
    assert result.termination_reason == "no_progress"
    assert result.violations[0]["type"] == "no_progress"


def test_07_max_epoch_guard():
    result = run_closed_loop_zero_noise(
        _twenty_case(), freeze_horizon=100, lookahead_horizon=500,
        rolling_step=100, time_limit=3, max_epochs=1,
    )

    assert not result.success
    assert result.status == "failed"
    assert result.termination_reason == "max_epoch_exceeded"
    assert any(v["type"] == "max_epoch_exceeded" for v in result.violations)


def test_08_solver_failure_and_feasible_timeout(monkeypatch=None):
    df = _twenty_case().head(1)
    old_get_schedule = closed_loop.get_schedule

    def fake_infeasible(*args, **kwargs):
        return {"status": "infeasible"}

    try:
        if monkeypatch is not None:
            monkeypatch.setattr(closed_loop, "get_schedule", fake_infeasible)
        else:
            closed_loop.get_schedule = fake_infeasible
        infeasible = run_closed_loop_zero_noise(
            df, freeze_horizon=100, lookahead_horizon=500, rolling_step=100,
        )
        assert not infeasible.success
        assert infeasible.termination_reason == "solver_failure"

        def fake_no_solution(*args, **kwargs):
            return {"status": "no_solution"}

        if monkeypatch is not None:
            monkeypatch.setattr(closed_loop, "get_schedule", fake_no_solution)
        else:
            closed_loop.get_schedule = fake_no_solution
        no_solution = run_closed_loop_zero_noise(
            df, freeze_horizon=100, lookahead_horizon=500, rolling_step=100,
        )
        assert not no_solution.success
        assert no_solution.termination_reason == "solver_failure"

        def fake_feasible_timeout(wdf, *args, **kwargs):
            row = wdf.iloc[0]
            sched = pd.DataFrame([{
                "id": row["id"], "recat": row["recat"],
                "operation": row["operation"], "runway": row["runway"],
                "target": row["target"], "scheduled_time": row["target"],
                "delay": 0.0,
            }])
            return {
                "schedule": sched, "objective": 0.0,
                "status": "feasible_timeout", "solve_time": 0.0,
            }

        if monkeypatch is not None:
            monkeypatch.setattr(closed_loop, "get_schedule", fake_feasible_timeout)
        else:
            closed_loop.get_schedule = fake_feasible_timeout
        feasible = run_closed_loop_zero_noise(
            df, freeze_horizon=100, lookahead_horizon=500, rolling_step=100,
        )
        assert feasible.success
        assert feasible.solver_logs.iloc[0]["solver_status"] == "feasible_timeout"
    finally:
        if monkeypatch is None:
            closed_loop.get_schedule = old_get_schedule


def test_09_global_verifier_mutation_detects_structured_violation():
    df = _twenty_case()
    result = run_closed_loop_zero_noise(
        df, freeze_horizon=100, lookahead_horizon=500,
        rolling_step=100, time_limit=3,
    )
    mutated = result.final_schedule.copy()
    idx = mutated.index[mutated["id"] == "F2"][0]
    mutated.loc[idx, "scheduled_time"] = 10.0
    mutated.loc[idx, "actual_start"] = 10.0

    violations = verify_global_actual_schedule(mutated, df, result.epoch_results)

    assert violations
    assert any(v["type"] == "same_runway" for v in violations), violations
    assert all("message" in v for v in violations)


def test_10_phase2c3_regression_smoke():
    result = _run_100({"F009": 120, "F049": 90})

    assert result.success
    assert {"n_flights", "n_executed", "n_epochs", "n_reschedules",
            "n_disturbances", "total_solve_time", "wall_time",
            "violation_count", "max_epoch_solve_time",
            "slowest_epoch_index"} <= set(result.metrics_basic)


def run_all():
    tests = [
        test_01_20_zero_noise_regression_structured_result,
        test_02_20_disturbance_regression,
        test_03_100_zero_noise_completes,
        test_04_100_controlled_disturbance_completes,
        test_05_reproducibility_and_no_cbc_artifacts,
        test_06_no_progress_guard,
        test_07_max_epoch_guard,
        test_08_solver_failure_and_feasible_timeout,
        test_09_global_verifier_mutation_detects_structured_violation,
        test_10_phase2c3_regression_smoke,
    ]
    passed = 0
    for test in tests:
        test()
        print(f"{test.__name__}: PASS")
        passed += 1
    print(f"\nPhase 2C.3: {passed}/{len(tests)} PASS")


if __name__ == "__main__":
    run_all()
