"""
Phase 2D.1 single-run experiment runner.

This module builds a reproducible disturbance list once, then feeds the same
records to FCFS, CPS-3, MILP one-shot and MILP rolling closed-loop.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.closed_loop import run_closed_loop_zero_noise, verify_global_actual_schedule
from models.des_simulator import FlightEvent, run_epoch
from models.policies import get_schedule


@dataclass(frozen=True)
class NoiseProfile:
    name: str
    eta_mean: float
    eta_std: float
    rot_mean: float
    rot_std: float


NOISE_PROFILES: dict[str, NoiseProfile] = {
    "zero": NoiseProfile("zero", 0.0, 0.0, 0.0, 0.0),
    "low": NoiseProfile("low", 10.0, 8.0, 4.0, 3.0),
    "medium": NoiseProfile("medium", 25.0, 18.0, 8.0, 6.0),
    "high": NoiseProfile("high", 45.0, 30.0, 15.0, 10.0),
}


@dataclass(frozen=True)
class FlightDisturbance:
    flight_id: str
    eta_delta: float
    rot_delta: float
    seed: int
    profile_name: str


@dataclass(frozen=True)
class RollingConfig:
    freeze_horizon: float = 100.0
    lookahead_horizon: float = 600.0
    rolling_step: float = 120.0
    time_limit: int = 3
    max_epochs: int | None = None


@dataclass(frozen=True)
class SingleRunMetrics:
    policy_name: str
    n_flights: int
    n_executed: int
    total_delay: float
    mean_delay: float
    p95_delay: float
    max_delay: float
    throughput: float
    runway_utilization: float
    solve_time: float
    wall_time: float
    n_reschedules: int
    violation_count: int


@dataclass(frozen=True)
class PolicyResult:
    policy_name: str
    success: bool
    status: str
    planned_schedule: pd.DataFrame
    actual_events: tuple[FlightEvent, ...]
    final_schedule: pd.DataFrame
    violations: tuple[dict, ...]
    solver_logs: pd.DataFrame | None
    epoch_results: tuple | None
    metrics: SingleRunMetrics
    run_metadata: dict = field(default_factory=dict)
    disturbances: tuple[FlightDisturbance, ...] = tuple()


@dataclass(frozen=True)
class ExperimentResult:
    experiment_metadata: dict
    input_flights: pd.DataFrame
    noise_profile: NoiseProfile
    seed: int
    disturbances: tuple[FlightDisturbance, ...]
    policy_results: dict[str, PolicyResult]
    validation_summary: dict


@dataclass(frozen=True)
class MonteCarloResult:
    success: bool
    status: str
    configuration: dict
    seeds: tuple[int, ...]
    raw_results: pd.DataFrame
    summary: pd.DataFrame
    paired_results: pd.DataFrame
    paired_summary: pd.DataFrame
    failures: tuple[dict, ...]
    run_metadata: dict


def get_noise_profile(profile: str | NoiseProfile) -> NoiseProfile:
    if isinstance(profile, NoiseProfile):
        return profile
    if profile not in NOISE_PROFILES:
        raise ValueError(f"Unknown noise profile: {profile!r}")
    return NOISE_PROFILES[profile]


def generate_disturbances(
    flights: pd.DataFrame,
    noise_profile: NoiseProfile,
    seed: int,
) -> list[FlightDisturbance]:
    """Generate one deterministic disturbance record per flight."""
    profile = get_noise_profile(noise_profile)
    if profile.name == "zero":
        return [
            FlightDisturbance(str(row["id"]), 0.0, 0.0, int(seed), profile.name)
            for _, row in flights.sort_values("id").iterrows()
        ]

    rng = np.random.default_rng(seed)
    disturbances: list[FlightDisturbance] = []
    for _, row in flights.sort_values("id").iterrows():
        eta_delta = max(0.0, float(rng.normal(profile.eta_mean, profile.eta_std)))
        rot_delta = max(0.0, float(rng.normal(profile.rot_mean, profile.rot_std)))
        disturbances.append(FlightDisturbance(
            flight_id=str(row["id"]),
            eta_delta=round(eta_delta, 3),
            rot_delta=round(rot_delta, 3),
            seed=int(seed),
            profile_name=profile.name,
        ))
    return disturbances


def _disturbance_maps(
    disturbances: Iterable[FlightDisturbance],
) -> tuple[dict[str, float], dict[str, float]]:
    eta = {d.flight_id: d.eta_delta for d in disturbances if d.eta_delta != 0}
    rot = {d.flight_id: d.rot_delta for d in disturbances if d.rot_delta != 0}
    return eta, rot


def _failure_policy_result(
    policy_name: str,
    flights: pd.DataFrame,
    disturbances: list[FlightDisturbance],
    status: str,
    termination_reason: str,
    wall_time: float,
) -> PolicyResult:
    metrics = SingleRunMetrics(
        policy_name=policy_name,
        n_flights=int(len(flights)),
        n_executed=0,
        total_delay=0.0,
        mean_delay=0.0,
        p95_delay=0.0,
        max_delay=0.0,
        throughput=0.0,
        runway_utilization=0.0,
        solve_time=0.0,
        wall_time=round(float(wall_time), 3),
        n_reschedules=0,
        violation_count=1,
    )
    return PolicyResult(
        policy_name=policy_name,
        success=False,
        status=status,
        planned_schedule=pd.DataFrame(),
        actual_events=tuple(),
        final_schedule=pd.DataFrame(),
        violations=({"type": termination_reason, "message": status},),
        solver_logs=None,
        epoch_results=None,
        metrics=metrics,
        run_metadata={"termination_reason": termination_reason},
        disturbances=tuple(disturbances),
    )


def _policy_completed(result: PolicyResult) -> bool:
    return (
        bool(result.success)
        and int(result.metrics.n_executed) == int(result.metrics.n_flights)
        and int(result.metrics.violation_count) == 0
    )


def _aggregate_experiment_status(policy_results: dict[str, PolicyResult]) -> str:
    if not policy_results:
        return "completed"
    if all(_policy_completed(result) for result in policy_results.values()):
        return "completed"
    return "completed_with_errors"


def _events_to_df(events: Iterable[FlightEvent], flights: pd.DataFrame) -> pd.DataFrame:
    meta = {row["id"]: row for row in flights.to_dict("records")}
    rows = []
    for e in events:
        src = meta[e.flight_id]
        rows.append({
            "id": e.flight_id,
            "recat": src["recat"],
            "operation": e.operation,
            "runway": e.runway,
            "target": float(e.target_time),
            "scheduled_time": round(float(e.actual_start), 1),
            "delay": round(max(0.0, e.actual_start - e.target_time), 1),
            "planned_start": round(float(e.scheduled_start), 1),
            "actual_start": round(float(e.actual_start), 1),
            "actual_end": round(float(e.actual_end), 1),
            "actual_rot": round(float(e.actual_rot), 1),
            "execution_delay": round(float(e.execution_delay), 1),
            "wait_cause": e.wait_cause,
            "disturbance_delay": round(float(e.disturbance_delay), 1),
            "rot_delta": round(float(e.rot_delta), 1),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("actual_start").reset_index(drop=True)


def _execute_planned_schedule(
    flights: pd.DataFrame,
    planned_schedule: pd.DataFrame,
    disturbances: list[FlightDisturbance],
) -> tuple[tuple[FlightEvent, ...], pd.DataFrame, tuple[dict, ...]]:
    eta, rot = _disturbance_maps(disturbances)
    until = float(flights["latest"].max()) + 100000.0
    epoch = run_epoch(
        planned_schedule,
        until=until,
        current_time=float(flights["earliest"].min()),
        source_df=flights,
        deterministic_rot=True,
        disturbance_profile=eta,
        rot_delta_profile=rot,
    )
    events = tuple(epoch.flight_events)
    final_schedule = _events_to_df(events, flights)
    violations = tuple(verify_global_actual_schedule(final_schedule, flights))
    return events, final_schedule, violations


def _compute_metrics(
    policy_name: str,
    flights: pd.DataFrame,
    events: tuple[FlightEvent, ...],
    violations: tuple[dict, ...],
    solve_time: float,
    wall_time: float,
    n_reschedules: int,
) -> SingleRunMetrics:
    delays = [max(0.0, e.actual_start - e.target_time) for e in events]
    if delays:
        total_delay = float(sum(delays))
        mean_delay = float(np.mean(delays))
        p95_delay = float(np.percentile(delays, 95))
        max_delay = float(max(delays))
    else:
        total_delay = mean_delay = p95_delay = max_delay = 0.0

    if events:
        start = min(e.actual_start for e in events)
        end = max(e.actual_end for e in events)
        span = max(1.0, end - start)
        throughput = len(events) / (span / 3600.0)
        runway_utilization = 100.0 * sum(e.actual_rot for e in events) / (span * 2.0)
    else:
        throughput = 0.0
        runway_utilization = 0.0

    return SingleRunMetrics(
        policy_name=policy_name,
        n_flights=int(len(flights)),
        n_executed=int(len(events)),
        total_delay=round(total_delay, 3),
        mean_delay=round(mean_delay, 3),
        p95_delay=round(p95_delay, 3),
        max_delay=round(max_delay, 3),
        throughput=round(float(throughput), 3),
        runway_utilization=round(float(runway_utilization), 3),
        solve_time=round(float(solve_time), 3),
        wall_time=round(float(wall_time), 3),
        n_reschedules=int(n_reschedules),
        violation_count=int(len(violations)),
    )


def _policy_from_schedule(
    policy_name: str,
    flights: pd.DataFrame,
    disturbances: list[FlightDisturbance],
    planned_result: dict | None,
    solve_time: float,
    wall_start: float,
) -> PolicyResult:
    if planned_result is None or "schedule" not in planned_result:
        wall_time = time.perf_counter() - wall_start
        metrics = _compute_metrics(policy_name, flights, tuple(), tuple(), solve_time, wall_time, 0)
        return PolicyResult(
            policy_name=policy_name,
            success=False,
            status="solver_failure",
            planned_schedule=pd.DataFrame(),
            actual_events=tuple(),
            final_schedule=pd.DataFrame(),
            violations=tuple(),
            solver_logs=None,
            epoch_results=None,
            metrics=metrics,
            run_metadata={"status": "solver_failure"},
            disturbances=tuple(disturbances),
        )

    planned = planned_result["schedule"]
    events, final_schedule, violations = _execute_planned_schedule(
        flights, planned, disturbances
    )
    wall_time = time.perf_counter() - wall_start
    metrics = _compute_metrics(
        policy_name, flights, events, violations, solve_time, wall_time, 0
    )
    return PolicyResult(
        policy_name=policy_name,
        success=len(events) == len(flights) and len(violations) == 0,
        status="completed" if len(events) == len(flights) else "partial",
        planned_schedule=planned,
        actual_events=events,
        final_schedule=final_schedule,
        violations=violations,
        solver_logs=None,
        epoch_results=None,
        metrics=metrics,
        run_metadata={"planned_status": planned_result.get("status")},
        disturbances=tuple(disturbances),
    )


def run_policy(
    flights: pd.DataFrame,
    policy_name: str,
    disturbances: list[FlightDisturbance],
    rolling_config: RollingConfig,
) -> PolicyResult:
    policy_key = policy_name.lower()
    wall_start = time.perf_counter()

    if policy_key == "fcfs":
        planned = get_schedule(flights, "FCFS")
        return _policy_from_schedule(policy_key, flights, disturbances, planned, 0.0, wall_start)
    if policy_key == "cps3":
        planned = get_schedule(flights, "CPS-3", k=3)
        return _policy_from_schedule(policy_key, flights, disturbances, planned, 0.0, wall_start)
    if policy_key == "milp_one_shot":
        planned = get_schedule(
            flights, "MILP", time_limit=rolling_config.time_limit, warm_start=True
        )
        solve_time = 0.0 if planned is None else float(planned.get("solve_time", 0.0))
        return _policy_from_schedule(policy_key, flights, disturbances, planned, solve_time, wall_start)
    if policy_key == "milp_rolling":
        eta, rot = _disturbance_maps(disturbances)
        result = run_closed_loop_zero_noise(
            flights,
            freeze_horizon=rolling_config.freeze_horizon,
            lookahead_horizon=rolling_config.lookahead_horizon,
            rolling_step=rolling_config.rolling_step,
            time_limit=rolling_config.time_limit,
            max_epochs=rolling_config.max_epochs,
            disturbance_profile=eta,
            rot_delta_profile=rot,
        )
        wall_time = time.perf_counter() - wall_start
        metrics = _compute_metrics(
            policy_key,
            flights,
            tuple(result.actual_events),
            tuple(result.violations),
            float(result.metrics_basic.get("total_solve_time", 0.0)),
            wall_time,
            int(result.n_reschedules),
        )
        return PolicyResult(
            policy_name=policy_key,
            success=result.success,
            status=result.status,
            planned_schedule=result.final_schedule,
            actual_events=tuple(result.actual_events),
            final_schedule=result.final_schedule,
            violations=tuple(result.violations),
            solver_logs=result.solver_logs,
            epoch_results=result.epoch_results,
            metrics=metrics,
            run_metadata=result.run_metadata,
            disturbances=tuple(disturbances),
        )
    raise ValueError(f"Unknown policy: {policy_name!r}")


def run_single_experiment(
    flights: pd.DataFrame,
    policies: list[str],
    noise_profile: NoiseProfile | str,
    seed: int,
    rolling_config: RollingConfig | None = None,
    disturbances: list[FlightDisturbance] | tuple[FlightDisturbance, ...] | None = None,
    dataset_metadata: dict | None = None,
) -> ExperimentResult:
    profile = get_noise_profile(noise_profile)
    rolling_config = rolling_config or RollingConfig()
    flights_df = flights.copy().reset_index(drop=True)
    disturbances = list(disturbances) if disturbances is not None else generate_disturbances(flights_df, profile, seed)

    policy_results: dict[str, PolicyResult] = {}
    for policy in policies:
        policy_key = policy.lower()
        wall_start = time.perf_counter()
        try:
            policy_results[policy_key] = run_policy(
                flights_df, policy, disturbances, rolling_config
            )
            if dataset_metadata:
                policy_results[policy_key].run_metadata["dataset_fingerprint"] = dataset_metadata.get("dataset_fingerprint")
                policy_results[policy_key].run_metadata["scenario_id"] = dataset_metadata.get("scenario_id")
                policy_results[policy_key].run_metadata["dataset_seed"] = dataset_metadata.get("dataset_seed")
        except Exception as ex:
            policy_results[policy_key] = _failure_policy_result(
                policy_key, flights_df, disturbances,
                status=f"failed: {type(ex).__name__}: {ex}",
                termination_reason="policy_exception",
                wall_time=time.perf_counter() - wall_start,
            )
            if dataset_metadata:
                policy_results[policy_key].run_metadata["dataset_fingerprint"] = dataset_metadata.get("dataset_fingerprint")
                policy_results[policy_key].run_metadata["scenario_id"] = dataset_metadata.get("scenario_id")
                policy_results[policy_key].run_metadata["dataset_seed"] = dataset_metadata.get("dataset_seed")

    validation_summary = {
        "n_policies": len(policy_results),
        "success_count": sum(1 for r in policy_results.values() if _policy_completed(r)),
        "failed_policies": [
            name for name, result in policy_results.items()
            if not _policy_completed(result)
        ],
        "status": _aggregate_experiment_status(policy_results),
        "violation_count_by_policy": {
            name: result.metrics.violation_count
            for name, result in policy_results.items()
        },
        "n_executed_by_policy": {
            name: result.metrics.n_executed
            for name, result in policy_results.items()
        },
    }
    return ExperimentResult(
        experiment_metadata={
            "created_at": datetime.now(timezone.utc).isoformat(),
            "phase": "2D.1",
            "status": _aggregate_experiment_status(policy_results),
            "policies": [p.lower() for p in policies],
            "rolling_config": rolling_config.__dict__,
            "scenario": dataset_metadata or {},
            "scenario_id": (dataset_metadata or {}).get("scenario_id"),
            "scenario_version": (dataset_metadata or {}).get("scenario_version"),
            "dataset_seed": (dataset_metadata or {}).get("dataset_seed"),
            "noise_seed": int(seed),
            "dataset_fingerprint": (dataset_metadata or {}).get("dataset_fingerprint"),
            "n_flights": int(len(flights_df)),
        },
        input_flights=flights_df,
        noise_profile=profile,
        seed=int(seed),
        disturbances=tuple(disturbances),
        policy_results=policy_results,
        validation_summary=validation_summary,
    )


RAW_COLUMNS = [
    "dataset", "dataset_fingerprint", "dataset_seed", "noise_profile",
    "replication_index", "seed", "noise_seed", "policy",
    "success", "status", "termination_reason", "n_flights", "n_executed",
    "total_delay", "mean_delay", "p95_delay", "max_delay", "throughput",
    "runway_utilization", "solve_time", "wall_time", "n_reschedules",
    "violation_count", "epoch_count", "disturbance_count",
    "failed_flight_count",
]

KPI_COLUMNS = [
    "total_delay", "mean_delay", "p95_delay", "max_delay", "throughput",
    "runway_utilization", "solve_time", "wall_time", "n_reschedules",
    "violation_count",
]


def make_seed_schedule(
    seeds: list[int] | tuple[int, ...] | None = None,
    n_replications: int | None = None,
    base_seed: int | None = None,
) -> tuple[int, ...]:
    if seeds is not None:
        out = tuple(int(s) for s in seeds)
    else:
        if n_replications is None or base_seed is None:
            raise ValueError("Either seeds or (n_replications, base_seed) is required")
        out = tuple(int(base_seed) + i for i in range(int(n_replications)))
    if len(out) != len(set(out)):
        raise ValueError(f"Duplicate seed(s) in schedule: {out}")
    return out


def _t_critical_975(df: int) -> float:
    table = {
        1: 12.706204736, 2: 4.302652730, 3: 3.182446305,
        4: 2.776445105, 5: 2.570581836, 6: 2.446911851,
        7: 2.364624252, 8: 2.306004135, 9: 2.262157163,
        10: 2.228138852, 11: 2.200985160, 12: 2.178812830,
        13: 2.160368656, 14: 2.144786688, 15: 2.131449546,
        16: 2.119905299, 17: 2.109815578, 18: 2.100922040,
        19: 2.093024054, 20: 2.085963447, 21: 2.079613845,
        22: 2.073873068, 23: 2.068657610, 24: 2.063898562,
        25: 2.059538553, 26: 2.055529439, 27: 2.051830516,
        28: 2.048407142, 29: 2.045229642, 30: 2.042272456,
    }
    return table.get(int(df), 1.959963984540054)


def _stats_row(values: pd.Series, requested: int) -> dict:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    n = int(len(clean))
    if n == 0:
        return {
            "n_requested": int(requested), "n_success": 0,
            "n_failed": int(requested), "success_rate": 0.0,
            "mean": np.nan, "std": np.nan, "median": np.nan,
            "p05": np.nan, "p25": np.nan, "p75": np.nan, "p95": np.nan,
            "min": np.nan, "max": np.nan,
            "ci95_low": np.nan, "ci95_high": np.nan,
        }
    mean = float(clean.mean())
    std = float(clean.std(ddof=1)) if n >= 2 else np.nan
    if n >= 2:
        half_width = _t_critical_975(n - 1) * std / np.sqrt(n)
        ci_low = mean - half_width
        ci_high = mean + half_width
    else:
        ci_low = np.nan
        ci_high = np.nan
    return {
        "n_requested": int(requested),
        "n_success": n,
        "n_failed": int(requested - n),
        "success_rate": float(n / requested) if requested else np.nan,
        "mean": mean,
        "std": std,
        "median": float(clean.median()),
        "p05": float(clean.quantile(0.05)),
        "p25": float(clean.quantile(0.25)),
        "p75": float(clean.quantile(0.75)),
        "p95": float(clean.quantile(0.95)),
        "min": float(clean.min()),
        "max": float(clean.max()),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
    }


def build_summary(raw_results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = raw_results.groupby(["dataset", "noise_profile", "policy"], dropna=False)
    for (dataset, profile, policy), group in groups:
        requested = len(group)
        success_group = group[group["success"] == True]  # noqa: E712
        for metric in KPI_COLUMNS:
            stat = _stats_row(success_group[metric], requested)
            rows.append({
                "dataset": dataset,
                "noise_profile": profile,
                "policy": policy,
                "metric": metric,
                **stat,
            })
    return pd.DataFrame(rows)


def _assert_single_dataset_fingerprint(raw_results: pd.DataFrame) -> None:
    if raw_results is None or len(raw_results) == 0 or "dataset_fingerprint" not in raw_results.columns:
        return
    grouped = raw_results.groupby(["dataset", "noise_profile", "replication_index", "seed"], dropna=False)
    mismatches = []
    for key, group in grouped:
        fingerprints = {str(v) for v in group["dataset_fingerprint"].dropna().unique()}
        if len(fingerprints) > 1:
            mismatches.append((key, sorted(fingerprints)))
    if mismatches:
        raise ValueError(f"Policy comparison requires one dataset fingerprint per paired run: {mismatches[:3]}")


def build_paired_results(raw_results: pd.DataFrame, baseline_policy: str = "fcfs") -> pd.DataFrame:
    _assert_single_dataset_fingerprint(raw_results)
    delta_metrics = ["total_delay", "mean_delay", "p95_delay", "max_delay"]
    rows = []
    raw = raw_results.copy()
    if "dataset_fingerprint" not in raw.columns:
        raw["dataset_fingerprint"] = raw["dataset"]
    keys = ["dataset", "dataset_fingerprint", "noise_profile", "replication_index", "seed"]
    for key, group in raw.groupby(keys, dropna=False):
        baseline = group[(group["policy"] == baseline_policy) & (group["success"] == True)]  # noqa: E712
        if len(baseline) != 1:
            continue
        brow = baseline.iloc[0]
        for _, crow in group.iterrows():
            policy = crow["policy"]
            if policy == baseline_policy or not bool(crow["success"]):
                continue
            for metric in delta_metrics:
                rows.append({
                    "dataset": key[0],
                    "dataset_fingerprint": key[1],
                    "noise_profile": key[2],
                    "replication_index": int(key[3]),
                    "seed": int(key[4]),
                    "noise_seed": int(key[4]),
                    "baseline_policy": baseline_policy,
                    "comparison_policy": policy,
                    "metric": metric,
                    "baseline_value": float(brow[metric]),
                    "comparison_value": float(crow[metric]),
                    "delta": float(crow[metric]) - float(brow[metric]),
                })
    return pd.DataFrame(rows)


def build_paired_summary(paired_results: pd.DataFrame) -> pd.DataFrame:
    if paired_results is None or len(paired_results) == 0:
        return pd.DataFrame(columns=[
            "dataset", "noise_profile", "comparison_policy", "metric",
            "mean_delta", "std_delta", "median_delta", "ci95_low",
            "ci95_high", "win_count", "tie_count", "loss_count",
            "n_valid_pairs",
        ])
    rows = []
    groups = paired_results.groupby(["dataset", "noise_profile", "comparison_policy", "metric"], dropna=False)
    for (dataset, profile, policy, metric), group in groups:
        deltas = pd.to_numeric(group["delta"], errors="coerce").dropna()
        n = len(deltas)
        mean = float(deltas.mean()) if n else np.nan
        std = float(deltas.std(ddof=1)) if n >= 2 else np.nan
        if n >= 2:
            half_width = _t_critical_975(n - 1) * std / np.sqrt(n)
            ci_low = mean - half_width
            ci_high = mean + half_width
        else:
            ci_low = np.nan
            ci_high = np.nan
        rows.append({
            "dataset": dataset,
            "noise_profile": profile,
            "comparison_policy": policy,
            "metric": metric,
            "mean_delta": mean,
            "std_delta": std,
            "median_delta": float(deltas.median()) if n else np.nan,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "win_count": int((deltas < 0).sum()),
            "tie_count": int((deltas == 0).sum()),
            "loss_count": int((deltas > 0).sum()),
            "n_valid_pairs": int(n),
        })
    return pd.DataFrame(rows)


def _raw_row(
    dataset: str,
    dataset_fingerprint: str | None,
    dataset_seed: int | None,
    profile_name: str,
    replication_index: int,
    seed: int,
    policy_name: str,
    policy_result: PolicyResult,
    disturbance_count: int,
) -> dict:
    success = bool(policy_result.success)
    metrics = policy_result.metrics
    termination = policy_result.run_metadata.get("termination_reason")
    row = {
        "dataset": dataset,
        "dataset_fingerprint": dataset_fingerprint,
        "dataset_seed": dataset_seed,
        "noise_profile": profile_name,
        "replication_index": int(replication_index),
        "seed": int(seed),
        "noise_seed": int(seed),
        "policy": policy_name,
        "success": success,
        "status": policy_result.status,
        "termination_reason": termination,
        "n_flights": metrics.n_flights,
        "n_executed": metrics.n_executed,
        "wall_time": metrics.wall_time,
        "n_reschedules": metrics.n_reschedules,
        "violation_count": metrics.violation_count,
        "epoch_count": len(policy_result.epoch_results) if policy_result.epoch_results is not None else 0,
        "disturbance_count": int(disturbance_count),
        "failed_flight_count": int(metrics.n_flights - metrics.n_executed),
    }
    for metric in [
        "total_delay", "mean_delay", "p95_delay", "max_delay", "throughput",
        "runway_utilization", "solve_time",
    ]:
        row[metric] = float(getattr(metrics, metric)) if success else np.nan
    return row


def run_monte_carlo(
    flights: pd.DataFrame,
    policies: list[str],
    noise_profiles: list[NoiseProfile | str],
    seeds: list[int] | tuple[int, ...] | None = None,
    rolling_config: RollingConfig | None = None,
    fail_fast: bool = False,
    progress_callback: Callable[[int, int, dict], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    n_replications: int | None = None,
    base_seed: int | None = None,
    dataset: str = "default",
    dataset_fingerprint: str | None = None,
    dataset_seed: int | None = None,
) -> MonteCarloResult:
    started_at = datetime.now(timezone.utc)
    wall_start = time.perf_counter()
    rolling_config = rolling_config or RollingConfig()
    profiles = [get_noise_profile(p) for p in noise_profiles]
    seed_schedule = make_seed_schedule(seeds=seeds, n_replications=n_replications, base_seed=base_seed)
    total_runs = len(profiles) * len(seed_schedule) * len(policies)
    raw_rows = []
    failures = []
    completed = 0
    status = "completed"

    for profile in profiles:
        for rep_idx, seed in enumerate(seed_schedule):
            if cancel_check is not None and cancel_check():
                status = "cancelled"
                break
            flights_df = flights.copy().reset_index(drop=True)
            disturbances = generate_disturbances(flights_df, profile, seed)
            exp = run_single_experiment(
                flights_df,
                policies,
                profile,
                seed,
                rolling_config,
                disturbances=disturbances,
            )
            disturbance_count = sum(
                1 for d in disturbances
                if d.eta_delta != 0 or d.rot_delta != 0
            )
            for policy in policies:
                policy_key = policy.lower()
                result = exp.policy_results[policy_key]
                row = _raw_row(
                    dataset, dataset_fingerprint, dataset_seed,
                    profile.name, rep_idx, seed,
                    policy_key, result, disturbance_count,
                )
                raw_rows.append(row)
                completed += 1
                if not result.success:
                    failure = {
                        "dataset": dataset,
                        "dataset_fingerprint": dataset_fingerprint,
                        "dataset_seed": dataset_seed,
                        "noise_profile": profile.name,
                        "replication_index": rep_idx,
                        "seed": seed,
                        "policy": policy_key,
                        "status": result.status,
                        "termination_reason": result.run_metadata.get("termination_reason"),
                    }
                    failures.append(failure)
                    if fail_fast:
                        status = "failed"
                if progress_callback is not None:
                    progress_callback(completed, total_runs, row)
                if status == "failed":
                    break
            if status in {"failed", "cancelled"}:
                break
        if status in {"failed", "cancelled"}:
            break

    raw = pd.DataFrame(raw_rows, columns=RAW_COLUMNS)
    summary = build_summary(raw) if len(raw) else pd.DataFrame()
    paired = build_paired_results(raw) if len(raw) else pd.DataFrame()
    paired_summary = build_paired_summary(paired)
    n_failed = int((raw["success"] == False).sum()) if len(raw) else 0  # noqa: E712
    if status == "completed" and n_failed > 0:
        status = "partial"
    finished_at = datetime.now(timezone.utc)
    metadata = {
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "wall_time": round(float(time.perf_counter() - wall_start), 3),
        "n_profiles": len(profiles),
        "n_policies": len(policies),
        "n_replications": len(seed_schedule),
        "n_runs_requested": total_runs,
        "n_runs_completed": int(len(raw)),
        "n_runs_failed": n_failed,
        "ci_method": "student-t",
        "dataset_fingerprint": dataset_fingerprint,
        "dataset_seed": dataset_seed,
        "base_noise_seed": seed_schedule[0] if seed_schedule else None,
    }
    return MonteCarloResult(
        success=status == "completed",
        status=status,
        configuration={
            "dataset": dataset,
            "dataset_fingerprint": dataset_fingerprint,
            "dataset_seed": dataset_seed,
            "base_noise_seed": seed_schedule[0] if seed_schedule else None,
            "policies": [p.lower() for p in policies],
            "noise_profiles": [p.name for p in profiles],
            "rolling_config": rolling_config.__dict__,
            "fail_fast": bool(fail_fast),
        },
        seeds=seed_schedule,
        raw_results=raw,
        summary=summary,
        paired_results=paired,
        paired_summary=paired_summary,
        failures=tuple(failures),
        run_metadata=metadata,
    )
