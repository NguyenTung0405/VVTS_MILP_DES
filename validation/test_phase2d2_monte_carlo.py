"""
Phase 2D.2 acceptance: Monte Carlo runner, KPI summaries and paired deltas.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import models.experiment_runner as er
from models.experiment_runner import (
    RAW_COLUMNS,
    RollingConfig,
    build_paired_results,
    build_paired_summary,
    build_summary,
    make_seed_schedule,
    run_monte_carlo,
)
from validation.test_phase2c3_scaling import _hundred_case
from validation.test_phase2c_disturbance import _twenty_case


POLICIES = ["fcfs", "cps3", "milp_one_shot", "milp_rolling"]


def _small_config():
    return RollingConfig(
        freeze_horizon=100, lookahead_horizon=500,
        rolling_step=100, time_limit=3, max_epochs=80,
    )


def _stable_raw(df: pd.DataFrame):
    cols = [
        "dataset", "noise_profile", "replication_index", "seed", "policy",
        "success", "status", "termination_reason", "n_flights",
        "n_executed", "total_delay", "mean_delay", "p95_delay",
        "max_delay", "throughput", "runway_utilization",
        "n_reschedules", "violation_count", "epoch_count",
        "disturbance_count", "failed_flight_count",
    ]
    return df.sort_values(["noise_profile", "seed", "policy"])[cols].reset_index(drop=True)


def _stable_summary(df: pd.DataFrame):
    stable = df[~df["metric"].isin(["wall_time", "solve_time"])].copy()
    return stable.sort_values(["noise_profile", "policy", "metric"]).reset_index(drop=True)


def test_01_seed_schedule():
    assert make_seed_schedule(n_replications=5, base_seed=100) == (100, 101, 102, 103, 104)
    assert make_seed_schedule(n_replications=5, base_seed=100) == (100, 101, 102, 103, 104)
    assert len(set(make_seed_schedule(n_replications=5, base_seed=100))) == 5


def test_02_raw_row_count_and_columns():
    result = run_monte_carlo(
        _twenty_case(), POLICIES, ["zero", "low"],
        seeds=[10, 11, 12], rolling_config=_small_config(),
        dataset="twenty",
    )

    assert len(result.raw_results) == 2 * 3 * 4
    assert list(result.raw_results.columns) == RAW_COLUMNS
    assert result.run_metadata["n_runs_requested"] == 24


def test_03_common_random_numbers_in_loop(monkeypatch=None):
    captured = {}
    original = er.run_policy

    def spy_run_policy(flights, policy_name, disturbances, rolling_config):
        captured.setdefault(policy_name.lower(), tuple(disturbances))
        return original(flights, policy_name, disturbances, rolling_config)

    if monkeypatch is not None:
        monkeypatch.setattr(er, "run_policy", spy_run_policy)
    else:
        er.run_policy = spy_run_policy
    try:
        run_monte_carlo(
            _twenty_case(), POLICIES, ["medium"], seeds=[99],
            rolling_config=_small_config(), dataset="twenty",
        )
    finally:
        if monkeypatch is None:
            er.run_policy = original

    assert set(captured) == set(POLICIES)
    first = captured["fcfs"]
    for policy in POLICIES:
        assert captured[policy] == first


def test_04_reproducibility():
    kwargs = dict(
        flights=_twenty_case(), policies=POLICIES, noise_profiles=["low", "medium"],
        seeds=[1, 2], rolling_config=_small_config(), dataset="twenty",
    )
    r1 = run_monte_carlo(**kwargs)
    r2 = run_monte_carlo(**kwargs)

    pd.testing.assert_frame_equal(_stable_raw(r1.raw_results), _stable_raw(r2.raw_results))
    pd.testing.assert_frame_equal(_stable_summary(r1.summary), _stable_summary(r2.summary), check_exact=False)
    pd.testing.assert_frame_equal(
        r1.paired_summary.sort_values(["noise_profile", "comparison_policy", "metric"]).reset_index(drop=True),
        r2.paired_summary.sort_values(["noise_profile", "comparison_policy", "metric"]).reset_index(drop=True),
        check_exact=False,
    )


def test_05_summary_calculation_synthetic():
    values = [6.0, 8.0, 10.0, 12.0, 14.0]
    rows = []
    for i, value in enumerate(values):
        rows.append({
            "dataset": "d", "noise_profile": "p", "replication_index": i,
            "seed": i, "policy": "fcfs", "success": True,
            "status": "completed", "termination_reason": None,
            "n_flights": 1, "n_executed": 1,
            "total_delay": value, "mean_delay": value,
            "p95_delay": value, "max_delay": value,
            "throughput": value, "runway_utilization": value,
            "solve_time": value, "wall_time": value,
            "n_reschedules": value, "violation_count": value,
            "epoch_count": 0, "disturbance_count": 0,
            "failed_flight_count": 0,
        })
    raw = pd.DataFrame(rows)
    summary = build_summary(raw)
    row = summary[(summary["policy"] == "fcfs") & (summary["metric"] == "total_delay")].iloc[0]

    assert row["mean"] == 10.0
    assert round(row["std"], 6) == round(np.std(values, ddof=1), 6)
    assert row["median"] == 10.0
    assert row["p05"] == np.quantile(values, 0.05)
    assert row["p25"] == 8.0
    assert row["p75"] == 12.0
    assert row["p95"] == np.quantile(values, 0.95)
    assert row["min"] == 6.0
    assert row["max"] == 14.0
    half_width = 2.776445105 * np.std(values, ddof=1) / math.sqrt(5)
    assert round(row["ci95_low"], 6) == round(10.0 - half_width, 6)
    assert round(row["ci95_high"], 6) == round(10.0 + half_width, 6)
    assert row["success_rate"] == 1.0


def test_06_paired_comparison_synthetic():
    rows = []
    for seed, fcfs, cps, milp, cps_success in [
        (1, 10.0, 8.0, 10.0, True),
        (2, 20.0, 25.0, 18.0, True),
        (3, 30.0, 40.0, 27.0, False),
    ]:
        for policy, value, success in [
            ("fcfs", fcfs, True),
            ("cps3", cps, cps_success),
            ("milp_one_shot", milp, True),
        ]:
            rows.append({
                "dataset": "d", "noise_profile": "p",
                "replication_index": seed - 1, "seed": seed,
                "policy": policy, "success": success,
                "status": "completed" if success else "failed",
                "termination_reason": None if success else "mock",
                "n_flights": 1, "n_executed": int(success),
                "total_delay": value, "mean_delay": value,
                "p95_delay": value, "max_delay": value,
                "throughput": 1.0, "runway_utilization": 1.0,
                "solve_time": 0.0, "wall_time": 1.0,
                "n_reschedules": 0, "violation_count": 0,
                "epoch_count": 0, "disturbance_count": 0,
                "failed_flight_count": 0,
            })
    raw = pd.DataFrame(rows)
    paired = build_paired_results(raw)
    summary = build_paired_summary(paired)

    cps_deltas = paired[(paired["comparison_policy"] == "cps3") & (paired["metric"] == "total_delay")]
    assert list(cps_deltas["delta"]) == [-2.0, 5.0]
    cps_summary = summary[
        (summary["comparison_policy"] == "cps3") &
        (summary["metric"] == "total_delay")
    ].iloc[0]
    assert cps_summary["win_count"] == 1
    assert cps_summary["loss_count"] == 1
    assert cps_summary["tie_count"] == 0
    assert cps_summary["n_valid_pairs"] == 2
    assert set(paired["seed"]) <= {1, 2, 3}


def test_07_failure_isolation(monkeypatch=None):
    original = er.run_policy

    def fail_cps(flights, policy_name, disturbances, rolling_config):
        if policy_name.lower() == "cps3":
            raise RuntimeError("mock failure")
        return original(flights, policy_name, disturbances, rolling_config)

    if monkeypatch is not None:
        monkeypatch.setattr(er, "run_policy", fail_cps)
    else:
        er.run_policy = fail_cps
    try:
        result = run_monte_carlo(
            _twenty_case(), POLICIES, ["zero"], seeds=[1],
            rolling_config=_small_config(), dataset="twenty",
            fail_fast=False,
        )
    finally:
        if monkeypatch is None:
            er.run_policy = original

    assert result.status == "partial"
    assert result.run_metadata["n_runs_failed"] == 1
    assert len(result.raw_results) == 4
    cps = result.raw_results[result.raw_results["policy"] == "cps3"].iloc[0]
    assert cps["success"] == False  # noqa: E712
    assert np.isnan(cps["total_delay"])
    assert result.raw_results[result.raw_results["policy"] == "fcfs"].iloc[0]["success"] == True  # noqa: E712


def test_08_policy_order_independence():
    kwargs = dict(
        flights=_twenty_case(), noise_profiles=["medium"], seeds=[5],
        rolling_config=_small_config(), dataset="twenty",
    )
    r1 = run_monte_carlo(policies=POLICIES, **kwargs)
    r2 = run_monte_carlo(policies=list(reversed(POLICIES)), **kwargs)

    pd.testing.assert_frame_equal(_stable_raw(r1.raw_results), _stable_raw(r2.raw_results))


def test_09_zero_noise_monte_carlo():
    result = run_monte_carlo(
        _twenty_case(), POLICIES, ["zero"], n_replications=3,
        base_seed=50, rolling_config=_small_config(), dataset="twenty",
    )

    assert len(result.raw_results) == 12
    assert result.raw_results["violation_count"].sum() == 0
    assert result.raw_results["disturbance_count"].sum() == 0
    fcfs_delays = result.raw_results[result.raw_results["policy"] == "fcfs"]["total_delay"].tolist()
    assert len(set(fcfs_delays)) == 1


def test_10_smoke_20_profiles_48_runs():
    result = run_monte_carlo(
        _twenty_case(), POLICIES, ["zero", "low", "medium", "high"],
        n_replications=3, base_seed=100, rolling_config=_small_config(),
        dataset="twenty",
    )

    assert result.status in {"completed", "partial"}
    assert len(result.raw_results) == 48
    assert result.run_metadata["n_runs_completed"] == 48
    assert len(result.summary) > 0
    assert len(result.paired_summary) > 0
    assert result.run_metadata["wall_time"] >= 0


def test_11_smoke_100_medium_8_runs():
    result = run_monte_carlo(
        _hundred_case(), POLICIES, ["medium"], n_replications=2,
        base_seed=7,
        rolling_config=RollingConfig(
            freeze_horizon=100, lookahead_horizon=600,
            rolling_step=120, time_limit=1, max_epochs=140,
        ),
        dataset="hundred",
    )

    assert len(result.raw_results) == 8
    assert result.run_metadata["n_runs_failed"] == 0
    assert result.raw_results["violation_count"].sum() == 0
    assert result.run_metadata["wall_time"] >= 0
    rolling = result.raw_results[result.raw_results["policy"] == "milp_rolling"]
    assert len(rolling) == 2


def test_12_phase2d2_regression_smoke():
    result = run_monte_carlo(
        _twenty_case(), ["fcfs"], ["zero"], seeds=[1],
        rolling_config=_small_config(), dataset="twenty",
    )
    assert result.success
    assert result.run_metadata["ci_method"] == "student-t"


def run_all():
    tests = [
        test_01_seed_schedule,
        test_02_raw_row_count_and_columns,
        test_03_common_random_numbers_in_loop,
        test_04_reproducibility,
        test_05_summary_calculation_synthetic,
        test_06_paired_comparison_synthetic,
        test_07_failure_isolation,
        test_08_policy_order_independence,
        test_09_zero_noise_monte_carlo,
        test_10_smoke_20_profiles_48_runs,
        test_11_smoke_100_medium_8_runs,
        test_12_phase2d2_regression_smoke,
    ]
    passed = 0
    for test in tests:
        test()
        print(f"{test.__name__}: PASS")
        passed += 1
    print(f"\nPhase 2D.2: {passed}/{len(tests)} PASS")


if __name__ == "__main__":
    run_all()
