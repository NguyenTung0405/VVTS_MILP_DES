"""
Phase 2D.3 reporting table builders for VVTS MILP-DES results.

The functions in this module are deliberately GUI-free. They convert the
structured simulation result objects into stable pandas tables that can be
used by Matplotlib, CSV/Excel/JSON exporters, and a future PySide6 GUI.
"""

from __future__ import annotations

import dataclasses
import enum
import json
from dataclasses import dataclass, fields
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


SCHEDULE_COLUMNS = [
    "flight_id", "policy", "operation_type", "runway", "recat",
    "target_time", "planned_start", "actual_start", "actual_end",
    "delay", "status", "epoch_index",
]

EPOCH_COLUMNS = [
    "epoch_index", "current_time", "next_epoch", "freeze_end",
    "lookahead_end", "n_executed", "n_committed", "n_planned", "n_future",
    "executed_ids", "committed_ids", "planned_ids", "future_ids",
    "changed_flight_ids", "disturbed_flight_ids", "solver_status",
    "solve_time", "boundary_before", "boundary_after",
]

TABLE_SCHEMAS: dict[str, list[str]] = {
    "input_flights": ["id", "recat", "operation", "runway", "earliest", "target", "latest", "weight"],
    "scenario_metadata": ["key", "value"],
    "disturbances": ["flight_id", "eta_delta", "rot_delta", "seed", "profile_name"],
    "planned_schedules": SCHEDULE_COLUMNS,
    "actual_schedules": SCHEDULE_COLUMNS,
    "policy_metrics": [
        "policy", "success", "status", "n_flights", "n_executed",
        "total_delay", "mean_delay", "p95_delay", "max_delay",
        "throughput", "runway_utilization", "solve_time", "wall_time",
        "n_reschedules", "violation_count", "termination_reason",
        "coverage_status", "comparison_eligible", "dataset_fingerprint",
        "scenario_id", "dataset_seed",
    ],
    "epoch_log": EPOCH_COLUMNS,
    "boundary_log": ["epoch_index", "kind", "boundary"],
    "solver_log": ["policy", "epoch", "solver_status", "solve_time", "objective"],
    "violations": ["policy", "type", "message", "flight_id", "epoch"],
    "monte_carlo_raw": [],
    "monte_carlo_summary": [],
    "paired_results": [],
    "paired_summary": [],
    "failures": ["policy", "status", "termination_reason", "message"],
    "metadata": ["key", "value"],
}


@dataclass(frozen=True)
class ReportingTables:
    input_flights: pd.DataFrame
    scenario_metadata: pd.DataFrame
    disturbances: pd.DataFrame
    planned_schedules: pd.DataFrame
    actual_schedules: pd.DataFrame
    policy_metrics: pd.DataFrame
    epoch_log: pd.DataFrame
    boundary_log: pd.DataFrame
    solver_log: pd.DataFrame
    violations: pd.DataFrame
    monte_carlo_raw: pd.DataFrame
    monte_carlo_summary: pd.DataFrame
    paired_results: pd.DataFrame
    paired_summary: pd.DataFrame
    failures: pd.DataFrame
    metadata: pd.DataFrame

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {field.name: getattr(self, field.name) for field in fields(self)}


def empty_table(name: str) -> pd.DataFrame:
    return pd.DataFrame(columns=TABLE_SCHEMAS.get(name, []))


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, pd.DataFrame):
        return [json_safe(row) for row in value.to_dict(orient="records")]
    if isinstance(value, pd.Series):
        return json_safe(value.to_dict())
    if dataclasses.is_dataclass(value):
        if hasattr(value, "to_dict") and callable(value.to_dict):
            return json_safe(value.to_dict())
        return json_safe(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(json_safe(k)): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return json_safe(value.to_dict())
    return str(value)


def serialize_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, set, frozenset)) or dataclasses.is_dataclass(value):
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
    if isinstance(value, np.generic):
        return value.item()
    return value


def serialize_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].map(serialize_cell)
    return out


def _records_from_dataclasses(records: tuple | list | None) -> pd.DataFrame:
    if not records:
        return empty_table("disturbances")
    return pd.DataFrame([json_safe(record) for record in records])


def _metadata_rows(mapping: dict | None, prefix: str = "") -> list[dict]:
    rows = []
    for key, value in (mapping or {}).items():
        name = f"{prefix}.{key}" if prefix else str(key)
        rows.append({"key": name, "value": json_safe(value)})
    return rows


def _scenario_metadata_table(mapping: dict | None) -> pd.DataFrame:
    return pd.DataFrame(_metadata_rows(mapping or {}), columns=TABLE_SCHEMAS["scenario_metadata"])


def _assert_policy_fingerprint_consistency(policy_results: dict[str, Any]) -> None:
    fingerprints = {
        str((result.run_metadata or {}).get("dataset_fingerprint"))
        for result in policy_results.values()
        if (result.run_metadata or {}).get("dataset_fingerprint") is not None
    }
    if len(fingerprints) > 1:
        raise ValueError(f"Policy results use different dataset fingerprints: {sorted(fingerprints)}")


def _normalize_schedule(
    df: pd.DataFrame | None,
    policy: str = "",
    status: str = "planned",
    epoch_index: int | None = None,
) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return empty_table("planned_schedules")
    rows = []
    for _, row in df.iterrows():
        flight_id = row.get("flight_id", row.get("id"))
        target = row.get("target_time", row.get("target"))
        planned = row.get("planned_start", row.get("scheduled_time", row.get("assigned_time")))
        actual = row.get("actual_start")
        if pd.isna(actual) if actual is not None else True:
            actual = np.nan
        actual_end = row.get("actual_end")
        delay_source = actual if actual is not None and not pd.isna(actual) else planned
        delay = np.nan
        if target is not None and delay_source is not None and not pd.isna(delay_source):
            delay = max(0.0, float(delay_source) - float(target))
        rows.append({
            "flight_id": str(flight_id),
            "policy": policy,
            "operation_type": row.get("operation_type", row.get("operation")),
            "runway": row.get("runway"),
            "recat": row.get("recat"),
            "target_time": float(target) if target is not None and not pd.isna(target) else np.nan,
            "planned_start": float(planned) if planned is not None and not pd.isna(planned) else np.nan,
            "actual_start": float(actual) if actual is not None and not pd.isna(actual) else np.nan,
            "actual_end": float(actual_end) if actual_end is not None and not pd.isna(actual_end) else np.nan,
            "delay": round(float(delay), 3) if not pd.isna(delay) else np.nan,
            "status": status,
            "epoch_index": epoch_index,
        })
    return pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def _events_to_actual_schedule(events: tuple | list, policy: str) -> pd.DataFrame:
    rows = []
    for event in events or []:
        rows.append({
            "flight_id": event.flight_id,
            "policy": policy,
            "operation_type": event.operation,
            "runway": event.runway,
            "recat": None,
            "target_time": float(event.target_time),
            "planned_start": float(event.scheduled_start),
            "actual_start": float(event.actual_start),
            "actual_end": float(event.actual_end),
            "delay": round(max(0.0, float(event.actual_start) - float(event.target_time)), 3),
            "status": "executed",
            "epoch_index": None,
        })
    return pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def _epoch_tables(epoch_results: tuple | list | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    epoch_rows = []
    boundary_rows = []
    for epoch in epoch_results or []:
        before = json_safe(epoch.boundary_before)
        after = json_safe(epoch.boundary_after)
        epoch_rows.append({
            "epoch_index": int(epoch.epoch_index),
            "current_time": float(epoch.current_time),
            "next_epoch": float(epoch.next_epoch),
            "freeze_end": float(epoch.freeze_end),
            "lookahead_end": float(epoch.lookahead_end),
            "n_executed": len(epoch.executed_ids),
            "n_committed": len(epoch.committed_ids),
            "n_planned": len(epoch.planned_ids),
            "n_future": len(epoch.future_ids),
            "executed_ids": list(epoch.executed_ids),
            "committed_ids": list(epoch.committed_ids),
            "planned_ids": list(epoch.planned_ids),
            "future_ids": list(epoch.future_ids),
            "changed_flight_ids": list(epoch.changed_flight_ids),
            "disturbed_flight_ids": list(epoch.disturbed_flight_ids),
            "solver_status": epoch.solver_status,
            "solve_time": float(epoch.solve_time),
            "boundary_before": before,
            "boundary_after": after,
        })
        boundary_rows.append({"epoch_index": int(epoch.epoch_index), "kind": "before", "boundary": before})
        boundary_rows.append({"epoch_index": int(epoch.epoch_index), "kind": "after", "boundary": after})
    return (
        pd.DataFrame(epoch_rows, columns=EPOCH_COLUMNS),
        pd.DataFrame(boundary_rows, columns=TABLE_SCHEMAS["boundary_log"]),
    )


def _violations_table(violations: tuple | list | None, policy: str = "") -> pd.DataFrame:
    rows = []
    for violation in violations or []:
        item = dict(json_safe(violation))
        item.setdefault("policy", policy)
        rows.append(item)
    if not rows:
        return empty_table("violations")
    return pd.DataFrame(rows)


def _policy_metric_row(result: Any) -> dict:
    metrics = json_safe(result.metrics)
    row = {"policy": result.policy_name, "success": bool(result.success), "status": result.status}
    row.update(metrics)
    row["termination_reason"] = (result.run_metadata or {}).get("termination_reason")
    n_flights = int(row.get("n_flights") or 0)
    n_executed = int(row.get("n_executed") or 0)
    violation_count = int(row.get("violation_count") or 0)
    complete = bool(row["success"]) and n_executed == n_flights and violation_count == 0
    if complete:
        coverage_status = "complete"
    elif n_executed < n_flights:
        coverage_status = "partial"
    else:
        coverage_status = "invalid"
    row["coverage_status"] = coverage_status
    row["comparison_eligible"] = complete
    row["dataset_fingerprint"] = (result.run_metadata or {}).get("dataset_fingerprint")
    row["scenario_id"] = (result.run_metadata or {}).get("scenario_id")
    row["dataset_seed"] = (result.run_metadata or {}).get("dataset_seed")
    return row


def _tables_from_policy_results(policy_results: dict[str, Any]) -> dict[str, pd.DataFrame]:
    planned, actual, metrics, solver_logs, violations, failures = [], [], [], [], [], []
    epoch_logs, boundary_logs = [], []
    for policy, result in policy_results.items():
        planned.append(_normalize_schedule(result.planned_schedule, policy, "planned"))
        actual_source = result.final_schedule if result.final_schedule is not None and len(result.final_schedule) else None
        if actual_source is not None:
            actual.append(_normalize_schedule(actual_source, policy, "executed"))
        else:
            actual.append(_events_to_actual_schedule(result.actual_events, policy))
        metrics.append(_policy_metric_row(result))
        if result.solver_logs is not None and len(result.solver_logs):
            log = result.solver_logs.copy()
            log.insert(0, "policy", policy)
            solver_logs.append(log)
        ep, bnd = _epoch_tables(result.epoch_results)
        if len(ep):
            ep.insert(0, "policy", policy)
            epoch_logs.append(ep)
        if len(bnd):
            bnd.insert(0, "policy", policy)
            boundary_logs.append(bnd)
        vdf = _violations_table(result.violations, policy)
        if len(vdf):
            violations.append(vdf)
        if not result.success:
            failures.append({
                "policy": policy,
                "status": result.status,
                "termination_reason": (result.run_metadata or {}).get("termination_reason"),
                "message": (result.violations[0].get("message") if result.violations else result.status),
            })
    return {
        "planned_schedules": pd.concat(planned, ignore_index=True) if planned else empty_table("planned_schedules"),
        "actual_schedules": pd.concat(actual, ignore_index=True) if actual else empty_table("actual_schedules"),
        "policy_metrics": pd.DataFrame(metrics, columns=TABLE_SCHEMAS["policy_metrics"]) if metrics else empty_table("policy_metrics"),
        "solver_log": pd.concat(solver_logs, ignore_index=True) if solver_logs else empty_table("solver_log"),
        "epoch_log": pd.concat(epoch_logs, ignore_index=True) if epoch_logs else empty_table("epoch_log"),
        "boundary_log": pd.concat(boundary_logs, ignore_index=True) if boundary_logs else empty_table("boundary_log"),
        "violations": pd.concat(violations, ignore_index=True) if violations else empty_table("violations"),
        "failures": pd.DataFrame(failures, columns=TABLE_SCHEMAS["failures"]) if failures else empty_table("failures"),
    }


def _tables_from_closed_loop(result: Any) -> dict[str, pd.DataFrame]:
    epoch_log, boundary_log = _epoch_tables(result.epoch_results)
    metrics = dict(json_safe(result.metrics_basic))
    n_flights = int(metrics.get("n_flights") or 0)
    n_executed = int(metrics.get("n_executed") or 0)
    violation_count = int(metrics.get("violation_count") or 0)
    complete = bool(result.success) and n_executed == n_flights and violation_count == 0
    metrics.update({
        "policy": result.run_metadata.get("policy", "milp_rolling") if result.run_metadata else "milp_rolling",
        "success": bool(result.success),
        "status": result.status,
        "termination_reason": result.termination_reason,
        "coverage_status": "complete" if complete else ("partial" if n_executed < n_flights else "invalid"),
        "comparison_eligible": complete,
    })
    return {
        "actual_schedules": _normalize_schedule(result.final_schedule, metrics["policy"], "executed"),
        "planned_schedules": empty_table("planned_schedules"),
        "policy_metrics": pd.DataFrame([metrics]),
        "epoch_log": epoch_log,
        "boundary_log": boundary_log,
        "solver_log": result.solver_logs.copy() if result.solver_logs is not None else empty_table("solver_log"),
        "violations": _violations_table(result.violations, metrics["policy"]),
        "failures": pd.DataFrame([{
            "policy": metrics["policy"],
            "status": result.status,
            "termination_reason": result.termination_reason,
            "message": result.violations[0].get("message") if result.violations else result.status,
        }]) if not result.success else empty_table("failures"),
    }


def _monte_carlo_failures(result: Any) -> pd.DataFrame:
    rows = [json_safe(item) for item in (result.failures or tuple())]
    if result.raw_results is not None and len(result.raw_results) and "success" in result.raw_results:
        failed = result.raw_results[result.raw_results["success"] == False]  # noqa: E712
        for _, row in failed.iterrows():
            rows.append({
                "policy": row.get("policy"),
                "status": row.get("status"),
                "termination_reason": row.get("termination_reason"),
                "message": row.get("termination_reason") or row.get("status"),
                "seed": row.get("seed"),
                "noise_profile": row.get("noise_profile"),
            })
    return pd.DataFrame(rows) if rows else empty_table("failures")


def build_reporting_tables(
    experiment_result: Any = None,
    monte_carlo_result: Any = None,
    closed_loop_result: Any = None,
) -> ReportingTables:
    tables = {name: empty_table(name) for name in TABLE_SCHEMAS}
    metadata_rows = [{
        "key": "created_at",
        "value": datetime.now(timezone.utc).isoformat(),
    }]

    if experiment_result is not None:
        _assert_policy_fingerprint_consistency(experiment_result.policy_results)
        tables["input_flights"] = experiment_result.input_flights.copy()
        scenario_metadata = (experiment_result.experiment_metadata or {}).get("scenario") or {}
        tables["scenario_metadata"] = _scenario_metadata_table(scenario_metadata)
        tables["disturbances"] = _records_from_dataclasses(experiment_result.disturbances)
        policy_tables = _tables_from_policy_results(experiment_result.policy_results)
        tables.update(policy_tables)
        metadata_rows += _metadata_rows(experiment_result.experiment_metadata, "experiment")
        metadata_rows += [
            {"key": "seed", "value": int(experiment_result.seed)},
            {"key": "noise_seed", "value": int(experiment_result.seed)},
            {"key": "dataset_fingerprint", "value": scenario_metadata.get("dataset_fingerprint")},
            {"key": "dataset_seed", "value": scenario_metadata.get("dataset_seed")},
            {"key": "scenario_id", "value": scenario_metadata.get("scenario_id")},
            {"key": "scenario_version", "value": scenario_metadata.get("scenario_version")},
            {"key": "noise_profile", "value": experiment_result.noise_profile.name},
            {"key": "n_flights", "value": int(len(experiment_result.input_flights))},
        ]

    if closed_loop_result is not None:
        closed_tables = _tables_from_closed_loop(closed_loop_result)
        for name, df in closed_tables.items():
            tables[name] = pd.concat([tables[name], df], ignore_index=True) if len(tables[name]) else df
        metadata_rows += _metadata_rows(closed_loop_result.run_metadata, "closed_loop")
        metadata_rows += [
            {"key": "closed_loop.status", "value": closed_loop_result.status},
            {"key": "closed_loop.n_success", "value": int(bool(closed_loop_result.success))},
            {"key": "closed_loop.n_failed", "value": int(not closed_loop_result.success)},
        ]

    if monte_carlo_result is not None:
        tables["monte_carlo_raw"] = monte_carlo_result.raw_results.copy()
        tables["monte_carlo_summary"] = monte_carlo_result.summary.copy()
        tables["paired_results"] = monte_carlo_result.paired_results.copy()
        tables["paired_summary"] = monte_carlo_result.paired_summary.copy()
        tables["failures"] = _monte_carlo_failures(monte_carlo_result)
        metadata_rows += _metadata_rows(monte_carlo_result.configuration, "monte_carlo.configuration")
        metadata_rows += _metadata_rows(monte_carlo_result.run_metadata, "monte_carlo")
        metadata_rows += [
            {"key": "monte_carlo.status", "value": monte_carlo_result.status},
            {"key": "monte_carlo.success", "value": bool(monte_carlo_result.success)},
            {"key": "monte_carlo.seeds", "value": list(monte_carlo_result.seeds)},
            {"key": "monte_carlo.dataset_fingerprint", "value": (monte_carlo_result.run_metadata or {}).get("dataset_fingerprint")},
            {"key": "monte_carlo.dataset_seed", "value": (monte_carlo_result.run_metadata or {}).get("dataset_seed")},
            {"key": "monte_carlo.base_noise_seed", "value": (monte_carlo_result.run_metadata or {}).get("base_noise_seed")},
        ]

    tables["metadata"] = pd.DataFrame(metadata_rows, columns=TABLE_SCHEMAS["metadata"])
    return ReportingTables(**tables)
