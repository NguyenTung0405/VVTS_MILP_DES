"""
Phase 2D.1 acceptance: reproducible noise profiles and single-run runner.

This is one replication only. Monte Carlo, CI aggregation, charts, exports
and GUI integration remain outside this phase.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.experiment_runner import (
    FlightDisturbance,
    NOISE_PROFILES,
    NoiseProfile,
    RollingConfig,
    generate_disturbances,
    run_policy,
    run_single_experiment,
)
from validation.test_phase2c3_scaling import _hundred_case
from validation.test_phase2c_disturbance import _twenty_case


POLICIES = ["fcfs", "cps3", "milp_one_shot", "milp_rolling"]


def _eta_rot_case() -> pd.DataFrame:
    return pd.DataFrame([
        {"id": "F1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 1000, "weight": 1.0},
        {"id": "F2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 80, "target": 80, "latest": 1000, "weight": 1.0},
        {"id": "F3", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 200, "target": 200, "latest": 1000, "weight": 1.0},
    ])


def _dist_map(disturbances):
    return {
        d.flight_id: (d.eta_delta, d.rot_delta, d.seed, d.profile_name)
        for d in disturbances
    }


def _schedule_key(df: pd.DataFrame):
    cols = ["id", "scheduled_time", "actual_start", "actual_end"]
    return tuple(
        tuple(row[c] for c in cols)
        for _, row in df.sort_values("id")[cols].iterrows()
    )


def test_01_zero_profile_regression():
    df = _twenty_case()
    disturbances = generate_disturbances(df, NOISE_PROFILES["zero"], seed=1)
    assert all(d.eta_delta == 0 and d.rot_delta == 0 for d in disturbances)

    exp = run_single_experiment(
        df, POLICIES, "zero", 1,
        RollingConfig(freeze_horizon=100, lookahead_horizon=500,
                      rolling_step=100, time_limit=3, max_epochs=80),
    )
    assert exp.policy_results["milp_rolling"].success
    assert exp.policy_results["milp_rolling"].metrics.violation_count == 0


def test_02_seed_reproducibility():
    df = _twenty_case()
    profile = NOISE_PROFILES["medium"]

    d1 = generate_disturbances(df, profile, seed=42)
    d2 = generate_disturbances(df, profile, seed=42)
    d3 = generate_disturbances(df, profile, seed=43)

    assert d1 == d2
    assert any(
        a.eta_delta != b.eta_delta or a.rot_delta != b.rot_delta
        for a, b in zip(d1, d3)
    )

    rc = RollingConfig(freeze_horizon=100, lookahead_horizon=500,
                       rolling_step=100, time_limit=3, max_epochs=80)
    e1 = run_single_experiment(df, POLICIES, profile, 42, rc)
    e2 = run_single_experiment(df, POLICIES, profile, 42, rc)
    for policy in POLICIES:
        key = policy.lower()
        assert _schedule_key(e1.policy_results[key].final_schedule) == _schedule_key(
            e2.policy_results[key].final_schedule
        )


def test_03_common_random_numbers():
    df = _twenty_case()
    exp = run_single_experiment(
        df, POLICIES, "medium", 11,
        RollingConfig(freeze_horizon=100, lookahead_horizon=500,
                      rolling_step=100, time_limit=3, max_epochs=80),
    )

    common = tuple(exp.disturbances)
    for result in exp.policy_results.values():
        assert result.disturbances == common
        assert _dist_map(result.disturbances) == _dist_map(common)


def test_04_eta_noise_affects_actual_start():
    df = _eta_rot_case()
    disturbances = [
        FlightDisturbance("F1", eta_delta=100.0, rot_delta=0.0, seed=1, profile_name="manual"),
        FlightDisturbance("F2", eta_delta=0.0, rot_delta=0.0, seed=1, profile_name="manual"),
        FlightDisturbance("F3", eta_delta=0.0, rot_delta=0.0, seed=1, profile_name="manual"),
    ]
    result = run_policy(
        df, "fcfs", disturbances,
        RollingConfig(freeze_horizon=100, lookahead_horizon=500,
                      rolling_step=100, time_limit=3),
    )
    events = {e.flight_id: e for e in result.actual_events}

    assert events["F1"].actual_start >= events["F1"].scheduled_start + 100
    assert events["F2"].actual_start >= events["F1"].actual_start + 80
    assert result.metrics.violation_count == 0


def test_05_rot_noise_affects_release_not_wake_reference():
    df = _eta_rot_case()
    disturbances = [
        FlightDisturbance("F1", eta_delta=0.0, rot_delta=100.0, seed=1, profile_name="manual"),
        FlightDisturbance("F2", eta_delta=0.0, rot_delta=0.0, seed=1, profile_name="manual"),
        FlightDisturbance("F3", eta_delta=0.0, rot_delta=0.0, seed=1, profile_name="manual"),
    ]
    result = run_policy(
        df, "fcfs", disturbances,
        RollingConfig(freeze_horizon=100, lookahead_horizon=500,
                      rolling_step=100, time_limit=3),
    )
    events = {e.flight_id: e for e in result.actual_events}

    assert events["F1"].actual_end == events["F1"].actual_start + 50 + 100
    assert events["F2"].actual_start >= events["F1"].actual_end
    assert result.metrics.violation_count == 0


def test_06_disturbance_applies_once_in_rolling():
    df = _eta_rot_case()
    disturbances = [
        FlightDisturbance("F1", eta_delta=100.0, rot_delta=25.0, seed=1, profile_name="manual"),
        FlightDisturbance("F2", eta_delta=0.0, rot_delta=0.0, seed=1, profile_name="manual"),
        FlightDisturbance("F3", eta_delta=0.0, rot_delta=0.0, seed=1, profile_name="manual"),
    ]
    result = run_policy(
        df, "milp_rolling", disturbances,
        RollingConfig(freeze_horizon=100, lookahead_horizon=500,
                      rolling_step=200, time_limit=3, max_epochs=20),
    )
    f1_events = [e for e in result.actual_events if e.flight_id == "F1"]

    assert len(f1_events) == 1
    assert f1_events[0].disturbance_delay == 100
    assert f1_events[0].rot_delta == 25


def test_07_policy_result_integrity():
    exp = run_single_experiment(
        _twenty_case(), POLICIES, "medium", 42,
        RollingConfig(freeze_horizon=100, lookahead_horizon=500,
                      rolling_step=100, time_limit=3, max_epochs=80),
    )

    for policy, result in exp.policy_results.items():
        assert len(result.final_schedule["id"]) == len(set(result.final_schedule["id"]))
        assert result.metrics.n_executed == len(result.actual_events)
        assert result.metrics.violation_count == len(result.violations)
        assert all(isinstance(v, dict) for v in result.violations)
        if policy == "milp_rolling":
            assert result.metrics.n_reschedules >= 0
        else:
            assert result.metrics.n_reschedules == 0
        for _, row in result.final_schedule.iterrows():
            assert row["runway"] == ("25R" if row["operation"] == "ARR" else "25L")


def test_08_policy_order_independence():
    df = _twenty_case()
    rc = RollingConfig(freeze_horizon=100, lookahead_horizon=500,
                       rolling_step=100, time_limit=3, max_epochs=80)
    exp1 = run_single_experiment(df, POLICIES, "medium", 77, rc)
    exp2 = run_single_experiment(df, list(reversed(POLICIES)), "medium", 77, rc)

    assert exp1.disturbances == exp2.disturbances
    for policy in POLICIES:
        key = policy.lower()
        assert _schedule_key(exp1.policy_results[key].final_schedule) == _schedule_key(
            exp2.policy_results[key].final_schedule
        )


def test_09_single_experiment_20_structured_result():
    exp = run_single_experiment(
        _twenty_case(), POLICIES, NoiseProfile("medium", 25, 18, 8, 6),
        42, RollingConfig(freeze_horizon=100, lookahead_horizon=500,
                          rolling_step=100, time_limit=3, max_epochs=80),
    )

    assert set(exp.policy_results) == set(POLICIES)
    assert len(exp.disturbances) == 20
    assert exp.validation_summary["n_policies"] == 4
    for result in exp.policy_results.values():
        assert result.planned_schedule is not None
        assert result.final_schedule is not None
        assert result.metrics.n_flights == 20


def test_10_smoke_100_four_policies():
    exp = run_single_experiment(
        _hundred_case(), POLICIES, "medium", 7,
        RollingConfig(freeze_horizon=100, lookahead_horizon=600,
                      rolling_step=120, time_limit=1, max_epochs=140),
    )

    assert exp.validation_summary["n_policies"] == 4
    for result in exp.policy_results.values():
        assert result.metrics.n_flights == 100
        assert result.metrics.wall_time >= 0
        assert result.metrics.n_executed == 100
        assert result.metrics.violation_count == 0
    assert len(exp.policy_results["milp_rolling"].solver_logs) > 0


def test_11_phase2d1_regression_smoke():
    assert set(NOISE_PROFILES) == {"zero", "low", "medium", "high"}
    assert NOISE_PROFILES["zero"].eta_std == 0


def run_all():
    tests = [
        test_01_zero_profile_regression,
        test_02_seed_reproducibility,
        test_03_common_random_numbers,
        test_04_eta_noise_affects_actual_start,
        test_05_rot_noise_affects_release_not_wake_reference,
        test_06_disturbance_applies_once_in_rolling,
        test_07_policy_result_integrity,
        test_08_policy_order_independence,
        test_09_single_experiment_20_structured_result,
        test_10_smoke_100_four_policies,
        test_11_phase2d1_regression_smoke,
    ]
    passed = 0
    for test in tests:
        test()
        print(f"{test.__name__}: PASS")
        passed += 1
    print(f"\nPhase 2D.1: {passed}/{len(tests)} PASS")


if __name__ == "__main__":
    run_all()
