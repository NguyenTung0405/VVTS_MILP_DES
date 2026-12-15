"""
Phase 2C closed-loop MILP-DES controller.

Scope through Phase 2C.2: deterministic DES with an optional controlled
one-shot disturbance profile. Random noise, Monte Carlo, KPI reporting and
UI/export work are intentionally deferred.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from dataclasses import dataclass, field

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from models.des_simulator import EpochResult, FlightEvent, run_epoch
from models.milp_solver import verify_rolling_schedule
from models.policies import get_schedule
from models.state_models import BoundaryState, RunwayBoundary, _freeze_records


def _np(v):
    try:
        import numpy as np
        if isinstance(v, np.str_):
            return str(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v)
        if isinstance(v, np.bool_):
            return bool(v)
    except Exception:
        pass
    return v


@dataclass(frozen=True)
class EpochSnapshot:
    epoch_index: int
    current_time: float
    next_epoch: float
    freeze_end: float
    lookahead_end: float
    boundary_before: BoundaryState
    boundary_after: BoundaryState
    planned_schedule: pd.DataFrame
    epoch_result: EpochResult
    executed_ids: tuple[str, ...]
    committed_ids: tuple[str, ...]
    planned_ids: tuple[str, ...]
    future_ids: tuple[str, ...]
    solver_status: str | None
    objective: float | None
    solve_time: float
    validation_errors: tuple[str, ...] = tuple()
    disturbance_applied: bool = False
    disturbed_flight_ids: tuple[str, ...] = tuple()
    planned_vs_actual: dict[str, tuple[float, float]] = field(default_factory=dict)
    changed_flight_ids: tuple[str, ...] = tuple()


@dataclass(frozen=True)
class ClosedLoopResult:
    success: bool
    status: str
    termination_reason: str | None
    final_schedule: pd.DataFrame
    actual_events: tuple[FlightEvent, ...]
    epoch_results: tuple[EpochSnapshot, ...]
    boundary_snapshots: tuple[BoundaryState, ...]
    solver_logs: pd.DataFrame
    validation_result: dict
    violations: tuple[dict, ...]
    metrics_basic: dict = field(default_factory=dict)
    disturbance_applied: bool = False
    disturbed_flight_ids: tuple[str, ...] = tuple()
    planned_vs_actual: dict[str, tuple[float, float]] = field(default_factory=dict)
    changed_flight_ids: tuple[str, ...] = tuple()
    n_reschedules: int = 0
    run_metadata: dict = field(default_factory=dict)


def _empty_boundary(current_time: float, epoch_index: int = 0) -> BoundaryState:
    return BoundaryState(
        current_time=float(current_time),
        epoch_index=int(epoch_index),
        runway_boundaries={
            "25R": RunwayBoundary.empty("25R"),
            "25L": RunwayBoundary.empty("25L"),
        },
    )


def _records_to_df(records: dict[str, dict]) -> pd.DataFrame | None:
    if not records:
        return None
    return pd.DataFrame(list(records.values())).sort_values(
        "scheduled_time"
    ).reset_index(drop=True)


def _row_to_record(row: pd.Series) -> dict:
    return {
        "id": _np(row["id"]),
        "recat": _np(row["recat"]),
        "operation": _np(row["operation"]),
        "runway": _np(row["runway"]),
        "target": float(row["target"]),
        "scheduled_time": float(row["scheduled_time"]),
        "delay": round(max(0.0, float(row["scheduled_time"]) - float(row["target"])), 1),
    }


def _event_to_record(event: FlightEvent, meta: dict[str, dict]) -> dict:
    src = meta[event.flight_id]
    return {
        "id": event.flight_id,
        "recat": src["recat"],
        "operation": event.operation,
        "runway": event.runway,
        "target": float(event.target_time),
        "scheduled_time": round(float(event.actual_start), 1),
        "delay": round(max(0.0, event.actual_start - event.target_time), 1),
        "planned_start": round(float(event.scheduled_start), 1),
        "actual_start": round(float(event.actual_start), 1),
        "actual_end": round(float(event.actual_end), 1),
        "actual_rot": round(float(event.actual_rot), 1),
        "execution_delay": round(float(event.execution_delay), 1),
        "wait_cause": event.wait_cause,
        "disturbance_delay": round(float(event.disturbance_delay), 1),
        "rot_delta": round(float(event.rot_delta), 1),
    }


def _epoch_result_from_events(
    events: list[FlightEvent],
    boundary_after: BoundaryState,
    sim_time: float,
) -> EpochResult:
    ordered = sorted(events, key=lambda event: (event.actual_start, event.flight_id))
    last_by_rwy: dict[str, FlightEvent | None] = {}
    for runway in ("25R", "25L"):
        runway_events = [event for event in ordered if event.runway == runway]
        last_by_rwy[runway] = (
            max(runway_events, key=lambda event: event.actual_start)
            if runway_events else None
        )

    rb_25r = boundary_after.runway_boundary("25R")
    rb_25l = boundary_after.runway_boundary("25L")
    disturbed = [
        event.flight_id for event in ordered
        if event.disturbance_delay != 0 or event.rot_delta != 0
    ]
    return EpochResult(
        flight_events=ordered,
        executed_flights=[event.flight_id for event in ordered],
        last_flight_25R=last_by_rwy["25R"].flight_id if last_by_rwy["25R"] else None,
        last_flight_25L=last_by_rwy["25L"].flight_id if last_by_rwy["25L"] else None,
        runway_available_25R=(
            rb_25r.runway_release_time if not rb_25r.is_empty() else None
        ),
        runway_available_25L=(
            rb_25l.runway_release_time if not rb_25l.is_empty() else None
        ),
        actual_start={event.flight_id: event.actual_start for event in ordered},
        actual_end={event.flight_id: event.actual_end for event in ordered},
        sim_time=float(sim_time),
        disturbance_applied=bool(disturbed),
        disturbed_flight_ids=disturbed,
        planned_vs_actual={
            event.flight_id: (event.scheduled_start, event.actual_start)
            for event in ordered
        },
    )


def _boundary_after_epoch(
    previous: BoundaryState,
    events: list[FlightEvent],
    meta: dict[str, dict],
    current_time: float,
    epoch_index: int,
    executed_ids: set[str],
    committed_records: dict[str, dict],
) -> BoundaryState:
    rb_map = {rwy: previous.runway_boundary(rwy) for rwy in ("25R", "25L")}
    for rwy in ("25R", "25L"):
        rwy_events = [e for e in events if e.runway == rwy]
        if not rwy_events:
            continue
        last = max(rwy_events, key=lambda e: e.actual_start)
        rb_map[rwy] = RunwayBoundary(
            runway=rwy,
            last_flight_id=last.flight_id,
            last_operation_type=last.operation,
            last_recat=meta[last.flight_id]["recat"],
            last_actual_start=float(last.actual_start),
            runway_release_time=float(last.actual_end),
        )

    pending = _records_to_df(committed_records)
    return BoundaryState(
        current_time=float(current_time),
        epoch_index=int(epoch_index),
        runway_boundaries=rb_map,
        executed_flight_ids=frozenset(executed_ids),
        committed_flight_ids=frozenset(committed_records.keys()),
        pending_schedule_records=_freeze_records(pending),
    )


def _solver_boundary(boundary: BoundaryState, wdf: pd.DataFrame,
                     fixed_df: pd.DataFrame | None) -> BoundaryState:
    input_ids = set(wdf["id"])
    committed = set(fixed_df["id"]) & input_ids if fixed_df is not None and len(fixed_df) else set()
    return BoundaryState(
        current_time=boundary.current_time,
        epoch_index=boundary.epoch_index,
        runway_boundaries={
            "25R": boundary.runway_boundary("25R"),
            "25L": boundary.runway_boundary("25L"),
        },
        executed_flight_ids=frozenset(set(boundary.executed_flight_ids) & input_ids),
        committed_flight_ids=frozenset(committed),
        pending_schedule_records=_freeze_records(fixed_df),
        seed=boundary.seed,
    )


def _event_df(events: list[FlightEvent], meta: dict[str, dict]) -> pd.DataFrame:
    rows = [_event_to_record(e, meta) for e in events]
    if not rows:
        return pd.DataFrame(columns=[
            "id", "recat", "operation", "runway", "target",
            "scheduled_time", "delay", "planned_start", "actual_start",
            "actual_end", "actual_rot", "execution_delay", "wait_cause",
            "disturbance_delay", "rot_delta",
        ])
    return pd.DataFrame(rows).sort_values("actual_start").reset_index(drop=True)


def _estimate_next_event_time(
    schedule: pd.DataFrame,
    *,
    current_time: float,
    boundary: BoundaryState,
    source_df: pd.DataFrame,
    already_executed: set[str],
    disturbance_profile: dict[str, float],
    rot_delta_profile: dict[str, float],
    applied_disturbances: set[str],
    search_until: float,
    seed: int,
) -> float | None:
    if schedule is None or len(schedule) == 0:
        return None
    probe = run_epoch(
        schedule,
        until=float(search_until),
        current_time=float(current_time),
        boundary=boundary,
        source_df=source_df,
        noise_map={},
        seed=int(seed),
        deterministic_rot=True,
        already_executed=set(already_executed),
        disturbance_profile=disturbance_profile,
        rot_delta_profile=rot_delta_profile,
        applied_disturbances=set(applied_disturbances),
    )
    if not probe.flight_events:
        return None
    return min(float(event.actual_start) for event in probe.flight_events)


def _violation(kind: str, message: str, **fields) -> dict:
    out = {"type": kind, "message": message}
    out.update(fields)
    return out


def _string_violation(message: str) -> dict:
    kind = "constraint"
    if message.startswith("Wake/ROT"):
        kind = "same_runway"
    elif message.startswith("Cross-RWY"):
        kind = "cross_runway"
    elif message.startswith("Boundary"):
        kind = "boundary"
    elif message.startswith("Missing") or message.startswith("Duplicate") or message.startswith("Unknown"):
        kind = "coverage"
    elif message.startswith("Time window"):
        kind = "time_window"
    elif message.startswith("Metadata mismatch"):
        kind = "metadata"
    return _violation(kind, message)


def verify_global_actual_schedule(
    schedule: pd.DataFrame,
    df: pd.DataFrame,
    epoch_results: tuple[EpochSnapshot, ...] | list[EpochSnapshot] | None = None,
) -> list[dict]:
    """Verify the stitched actual schedule and epoch boundary continuity."""
    violations = [_string_violation(v) for v in verify_rolling_schedule(schedule, df)]
    if schedule is None or len(schedule) == 0:
        return violations

    op_to_runway = {"ARR": "25R", "DEP": "25L"}
    for _, row in schedule.iterrows():
        expected = op_to_runway.get(row.get("operation"))
        if expected is not None and row.get("runway") != expected:
            violations.append(_violation(
                "runway_assignment",
                f"Runway assignment: {row['id']} {row.get('operation')} uses {row.get('runway')} != {expected}",
                flight_id=row["id"],
                expected_runway=expected,
                actual_runway=row.get("runway"),
            ))

    if epoch_results:
        for prev, curr in zip(epoch_results, epoch_results[1:]):
            for runway in ("25R", "25L"):
                if prev.boundary_after.runway_boundary(runway) != curr.boundary_before.runway_boundary(runway):
                    violations.append(_violation(
                        "boundary_continuity",
                        f"Boundary continuity mismatch on {runway} between epoch {prev.epoch_index} and {curr.epoch_index}",
                        runway=runway,
                        prev_epoch=prev.epoch_index,
                        curr_epoch=curr.epoch_index,
                    ))
    return violations


def _metrics_basic(
    n_flights: int,
    actual_events: list[FlightEvent],
    snapshots: list[EpochSnapshot],
    logs: list[dict],
    violations: tuple[dict, ...],
    n_disturbances: int,
    wall_time: float,
) -> dict:
    solve_times = [float(log.get("solve_time", 0.0) or 0.0) for log in logs]
    max_solve = max(solve_times) if solve_times else 0.0
    slowest_epoch = -1
    if solve_times:
        slowest_idx = solve_times.index(max_solve)
        slowest_epoch = int(logs[slowest_idx].get("epoch", slowest_idx))
    return {
        "n_flights": int(n_flights),
        "n_executed": int(len(actual_events)),
        "n_epochs": int(len(snapshots)),
        "n_reschedules": int(sum(1 for s in snapshots if s.changed_flight_ids)),
        "n_disturbances": int(n_disturbances),
        "total_solve_time": round(float(sum(solve_times)), 3),
        "wall_time": round(float(wall_time), 3),
        "violation_count": int(len(violations)),
        "max_epoch_solve_time": round(float(max_solve), 3),
        "slowest_epoch_index": slowest_epoch,
    }


def _result(
    *,
    success: bool,
    status: str,
    termination_reason: str | None,
    src: pd.DataFrame,
    final_schedule: pd.DataFrame,
    actual_events: list[FlightEvent],
    snapshots: list[EpochSnapshot],
    boundaries: list[BoundaryState],
    logs: list[dict],
    violations: tuple[dict, ...],
    all_disturbed_ids: set[str],
    all_planned_vs_actual: dict[str, tuple[float, float]],
    all_changed_ids: set[str],
    disturbance_profile: dict[str, float],
    freeze_horizon: float,
    lookahead_horizon: float,
    rolling_step: float,
    policy: str,
    wall_start: float,
) -> ClosedLoopResult:
    wall_time = time.perf_counter() - wall_start
    metrics = _metrics_basic(
        len(src), actual_events, snapshots, logs, violations,
        len(all_disturbed_ids), wall_time,
    )
    validation = {
        "ok": len(violations) == 0,
        "violations": list(violations),
        "errors": [v["message"] for v in violations],
    }
    n_reschedules = metrics["n_reschedules"]
    return ClosedLoopResult(
        success=bool(success),
        status=status,
        termination_reason=termination_reason,
        final_schedule=final_schedule,
        actual_events=tuple(actual_events),
        epoch_results=tuple(snapshots),
        boundary_snapshots=tuple(boundaries),
        solver_logs=pd.DataFrame(logs),
        validation_result=validation,
        violations=violations,
        metrics_basic=metrics,
        disturbance_applied=bool(all_disturbed_ids),
        disturbed_flight_ids=tuple(sorted(all_disturbed_ids)),
        planned_vs_actual=dict(all_planned_vs_actual),
        changed_flight_ids=tuple(sorted(all_changed_ids)),
        n_reschedules=n_reschedules,
        run_metadata={
            "policy": policy,
            "mode": "zero_noise",
            "noise_std": 0.0,
            "deterministic_rot": True,
            "freeze_horizon": float(freeze_horizon),
            "lookahead_horizon": float(lookahead_horizon),
            "rolling_step": float(rolling_step),
            "n_epochs": len(snapshots),
            "disturbance_profile": dict(disturbance_profile),
            "disturbance_applied": bool(all_disturbed_ids),
            "disturbed_flight_ids": tuple(sorted(all_disturbed_ids)),
            "n_reschedules": n_reschedules,
            "success": bool(success),
            "status": status,
            "termination_reason": termination_reason,
        },
    )


def run_closed_loop_zero_noise(
    df: pd.DataFrame,
    policy: str = "MILP",
    epoch_start: float | None = None,
    freeze_horizon: float = cfg.HORIZON_SLIDE,
    lookahead_horizon: float = cfg.HORIZON_WINDOW,
    rolling_step: float = cfg.HORIZON_SLIDE,
    time_limit: int = cfg.CBC_TIME_LIMIT,
    warm_start: bool = True,
    max_epochs: int | None = None,
    initial_boundary: BoundaryState | None = None,
    disturbance_profile: dict[str, float] | None = None,
    rot_delta_profile: dict[str, float] | None = None,
    no_progress_epoch_limit: int | None = None,
) -> ClosedLoopResult:
    """Run closed-loop MILP-DES with optional deterministic disturbance."""
    wall_start = time.perf_counter()
    if df is None or len(df) == 0:
        raise ValueError("input df is empty/None")
    if freeze_horizon < 0:
        raise ValueError("freeze_horizon must be >= 0")
    if lookahead_horizon <= freeze_horizon:
        raise ValueError("lookahead_horizon must be > freeze_horizon")
    if rolling_step <= 0:
        raise ValueError("rolling_step must be > 0")

    src = df.copy().reset_index(drop=True)
    all_ids = set(src["id"])
    meta = {r["id"]: {k: _np(v) for k, v in r.items()}
            for r in src.to_dict("records")}
    target = {r["id"]: float(r["target"]) for r in src.to_dict("records")}
    disturbance_profile = {
        str(fid): float(delay)
        for fid, delay in (disturbance_profile or {}).items()
        if float(delay) != 0.0
    }
    rot_delta_profile = {
        str(fid): float(delay)
        for fid, delay in (rot_delta_profile or {}).items()
        if float(delay) != 0.0
    }
    current_time = float(epoch_start if epoch_start is not None else src["earliest"].min())
    max_epochs = int(max_epochs if max_epochs is not None else len(src) * 3 + 10)
    no_progress_epoch_limit = int(
        no_progress_epoch_limit if no_progress_epoch_limit is not None
        else max(5, len(src) + 5)
    )
    search_until = float(src["latest"].max()) + 100000.0

    boundary = initial_boundary or _empty_boundary(current_time)
    executed_ids: set[str] = set(boundary.executed_flight_ids)
    committed_records: dict[str, dict] = {}
    actual_events: list[FlightEvent] = []
    event_records: dict[str, dict] = {}
    snapshots: list[EpochSnapshot] = []
    boundaries: list[BoundaryState] = [boundary]
    logs: list[dict] = []
    applied_disturbances: set[str] = set()
    all_disturbed_ids: set[str] = set()
    all_planned_vs_actual: dict[str, tuple[float, float]] = {}
    all_changed_ids: set[str] = set()
    previous_planned_times: dict[str, float] = {}
    no_progress_count = 0

    epoch_index = 0
    while len(executed_ids) < len(all_ids) and epoch_index < max_epochs:
        next_epoch = current_time + rolling_step
        freeze_end = current_time + freeze_horizon
        lookahead_end = current_time + lookahead_horizon
        boundary_before = boundary

        fixed_df = _records_to_df(committed_records)
        pre_epoch_events: list[FlightEvent] = []
        pre_epoch_schedule = pd.DataFrame()
        solver_boundary_base = boundary_before
        if fixed_df is not None and len(fixed_df) > 0:
            due_mask = pd.to_numeric(
                fixed_df["scheduled_time"], errors="coerce"
            ) <= current_time + 1e-9
            due_df = fixed_df.loc[due_mask].copy()
            if len(due_df) > 0:
                pre_des = run_epoch(
                    due_df,
                    until=next_epoch,
                    current_time=current_time,
                    boundary=boundary_before,
                    source_df=src,
                    noise_map={},
                    seed=epoch_index,
                    deterministic_rot=True,
                    already_executed=executed_ids,
                    disturbance_profile=disturbance_profile,
                    rot_delta_profile=rot_delta_profile,
                    applied_disturbances=applied_disturbances,
                )
                pre_epoch_events = list(pre_des.flight_events)
                pre_event_ids = {event.flight_id for event in pre_epoch_events}
                if pre_event_ids:
                    pre_epoch_schedule = due_df[
                        due_df["id"].isin(pre_event_ids)
                    ].copy()
                for event in pre_epoch_events:
                    executed_ids.add(event.flight_id)
                    committed_records.pop(event.flight_id, None)
                    actual_events.append(event)
                    event_records[event.flight_id] = _event_to_record(event, meta)
                    if event.disturbance_delay != 0 or event.rot_delta != 0:
                        applied_disturbances.add(event.flight_id)
                        all_disturbed_ids.add(event.flight_id)
                all_planned_vs_actual.update(pre_des.planned_vs_actual)
                if pre_epoch_events:
                    solver_boundary_base = _boundary_after_epoch(
                        boundary_before,
                        pre_epoch_events,
                        meta,
                        current_time,
                        epoch_index,
                        executed_ids,
                        committed_records,
                    )

                blocked_due = sorted(set(due_df["id"]) - pre_event_ids)
                if blocked_due:
                    next_event_time = _estimate_next_event_time(
                        due_df,
                        current_time=current_time,
                        boundary=boundary_before,
                        source_df=src,
                        already_executed=executed_ids,
                        disturbance_profile=disturbance_profile,
                        rot_delta_profile=rot_delta_profile,
                        applied_disturbances=applied_disturbances,
                        search_until=search_until,
                        seed=epoch_index,
                    )
                    effective_next_epoch = float(next_epoch)
                    expected_idle = (
                        next_event_time is not None
                        and next_event_time > current_time + 1e-9
                    )
                    if expected_idle and next_event_time >= next_epoch - 1e-9:
                        effective_next_epoch = float(next_event_time)
                    boundary = _boundary_after_epoch(
                        boundary_before,
                        pre_epoch_events,
                        meta,
                        effective_next_epoch,
                        epoch_index + 1,
                        executed_ids,
                        committed_records,
                    )
                    boundaries.append(boundary)
                    combined_epoch_des = _epoch_result_from_events(
                        pre_epoch_events, boundary, effective_next_epoch,
                    )
                    snapshot = EpochSnapshot(
                        epoch_index=epoch_index,
                        current_time=float(current_time),
                        next_epoch=float(effective_next_epoch),
                        freeze_end=float(freeze_end),
                        lookahead_end=float(lookahead_end),
                        boundary_before=boundary_before,
                        boundary_after=boundary,
                        planned_schedule=due_df,
                        epoch_result=combined_epoch_des,
                        executed_ids=tuple(sorted(executed_ids)),
                        committed_ids=tuple(sorted(committed_records.keys())),
                        planned_ids=tuple(),
                        future_ids=tuple(sorted(
                            fid for fid in all_ids if fid not in executed_ids
                            and fid not in committed_records
                        )),
                        solver_status="pending_committed",
                        objective=None,
                        solve_time=0.0,
                        validation_errors=tuple(),
                        disturbance_applied=combined_epoch_des.disturbance_applied,
                        disturbed_flight_ids=tuple(combined_epoch_des.disturbed_flight_ids),
                        planned_vs_actual=dict(combined_epoch_des.planned_vs_actual),
                        changed_flight_ids=tuple(),
                    )
                    snapshots.append(snapshot)
                    logs.append({
                        "epoch": epoch_index,
                        "epoch_start": float(current_time),
                        "next_epoch": float(effective_next_epoch),
                        "freeze_end": float(freeze_end),
                        "lookahead_end": float(lookahead_end),
                        "n_executed": len(executed_ids),
                        "n_committed": len(committed_records),
                        "n_planned": 0,
                        "n_future": len(snapshot.future_ids),
                        "solver_status": "pending_committed",
                        "objective": None,
                        "solve_time": 0.0,
                        "events_executed": len(pre_epoch_events),
                        "disturbance_applied": combined_epoch_des.disturbance_applied,
                        "disturbed_flight_ids": tuple(combined_epoch_des.disturbed_flight_ids),
                        "changed_flight_ids": tuple(),
                        "blocked_committed_ids": tuple(blocked_due),
                        "next_meaningful_event_time": next_event_time,
                    })
                    if pre_epoch_events or expected_idle:
                        no_progress_count = 0
                    else:
                        no_progress_count += 1
                    if no_progress_count >= no_progress_epoch_limit:
                        final_df = _event_df(actual_events, meta)
                        violation = _violation(
                            "no_progress",
                            f"No new executed flights for {no_progress_count} consecutive epoch(s)",
                            epoch=epoch_index,
                            current_time=float(current_time),
                            next_epoch=float(effective_next_epoch),
                        )
                        return _result(
                            success=False, status="failed",
                            termination_reason="no_progress",
                            src=src, final_schedule=final_df,
                            actual_events=actual_events, snapshots=snapshots,
                            boundaries=boundaries, logs=logs,
                            violations=(violation,),
                            all_disturbed_ids=all_disturbed_ids,
                            all_planned_vs_actual=all_planned_vs_actual,
                            all_changed_ids=all_changed_ids,
                            disturbance_profile=disturbance_profile,
                            freeze_horizon=freeze_horizon,
                            lookahead_horizon=lookahead_horizon,
                            rolling_step=rolling_step,
                            policy=policy,
                            wall_start=wall_start,
                        )
                    current_time = effective_next_epoch
                    epoch_index += 1
                    continue
                if pre_epoch_events:
                    boundary = _boundary_after_epoch(
                        boundary_before,
                        pre_epoch_events,
                        meta,
                        next_epoch,
                        epoch_index + 1,
                        executed_ids,
                        committed_records,
                    )
                    boundaries.append(boundary)
                    combined_epoch_des = _epoch_result_from_events(
                        pre_epoch_events, boundary, next_epoch,
                    )
                    snapshot = EpochSnapshot(
                        epoch_index=epoch_index,
                        current_time=float(current_time),
                        next_epoch=float(next_epoch),
                        freeze_end=float(freeze_end),
                        lookahead_end=float(lookahead_end),
                        boundary_before=boundary_before,
                        boundary_after=boundary,
                        planned_schedule=pre_epoch_schedule,
                        epoch_result=combined_epoch_des,
                        executed_ids=tuple(sorted(executed_ids)),
                        committed_ids=tuple(sorted(committed_records.keys())),
                        planned_ids=tuple(),
                        future_ids=tuple(sorted(
                            fid for fid in all_ids if fid not in executed_ids
                            and fid not in committed_records
                        )),
                        solver_status="committed_executed",
                        objective=None,
                        solve_time=0.0,
                        validation_errors=tuple(),
                        disturbance_applied=combined_epoch_des.disturbance_applied,
                        disturbed_flight_ids=tuple(combined_epoch_des.disturbed_flight_ids),
                        planned_vs_actual=dict(combined_epoch_des.planned_vs_actual),
                        changed_flight_ids=tuple(),
                    )
                    snapshots.append(snapshot)
                    logs.append({
                        "epoch": epoch_index,
                        "epoch_start": float(current_time),
                        "next_epoch": float(next_epoch),
                        "freeze_end": float(freeze_end),
                        "lookahead_end": float(lookahead_end),
                        "n_executed": len(executed_ids),
                        "n_committed": len(committed_records),
                        "n_planned": 0,
                        "n_future": len(snapshot.future_ids),
                        "solver_status": "committed_executed",
                        "objective": None,
                        "solve_time": 0.0,
                        "events_executed": len(pre_epoch_events),
                        "disturbance_applied": combined_epoch_des.disturbance_applied,
                        "disturbed_flight_ids": tuple(combined_epoch_des.disturbed_flight_ids),
                        "changed_flight_ids": tuple(),
                    })
                    no_progress_count = 0
                    current_time = next_epoch
                    epoch_index += 1
                    continue

        fixed_df = _records_to_df(committed_records)
        lookahead_ids = {
            fid for fid in all_ids
            if fid not in executed_ids
            and (fid in committed_records or target[fid] < lookahead_end)
        }
        if not lookahead_ids:
            remaining_targets = [
                target[fid] for fid in all_ids
                if fid not in executed_ids and fid not in committed_records
            ]
            if not remaining_targets:
                break
            current_time = max(next_epoch, min(remaining_targets) - freeze_horizon * 0.5)
            boundary = _boundary_after_epoch(
                solver_boundary_base, [], meta, current_time, epoch_index + 1,
                executed_ids, committed_records,
            )
            boundaries.append(boundary)
            epoch_index += 1
            continue

        wdf = src[src["id"].isin(lookahead_ids)].copy()
        sb = _solver_boundary(solver_boundary_base, wdf, fixed_df)
        result = get_schedule(
            wdf,
            policy,
            boundary=sb,
            fixed_schedule=fixed_df,
            time_limit=time_limit,
            warm_start=warm_start,
        )
        solver_status = result.get("status") if result is not None else None
        if (
            result is None
            or "schedule" not in result
            or str(solver_status).lower() in {"infeasible", "no_solution"}
        ):
            recovery_df = pd.DataFrame()
            if fixed_df is not None and len(fixed_df) > 0:
                recovery_mask = pd.to_numeric(
                    fixed_df["scheduled_time"], errors="coerce"
                ) <= next_epoch + 1e-9
                recovery_df = fixed_df.loc[recovery_mask].copy()
            if len(recovery_df) > 0:
                recovery_des = run_epoch(
                    recovery_df,
                    until=next_epoch,
                    current_time=current_time,
                    boundary=solver_boundary_base,
                    source_df=src,
                    noise_map={},
                    seed=epoch_index,
                    deterministic_rot=True,
                    already_executed=executed_ids,
                    disturbance_profile=disturbance_profile,
                    rot_delta_profile=rot_delta_profile,
                    applied_disturbances=applied_disturbances,
                )
                recovery_events = list(recovery_des.flight_events)
                recovery_event_ids = {event.flight_id for event in recovery_events}
                for event in recovery_events:
                    executed_ids.add(event.flight_id)
                    committed_records.pop(event.flight_id, None)
                    actual_events.append(event)
                    event_records[event.flight_id] = _event_to_record(event, meta)
                    if event.disturbance_delay != 0 or event.rot_delta != 0:
                        applied_disturbances.add(event.flight_id)
                        all_disturbed_ids.add(event.flight_id)
                all_planned_vs_actual.update(recovery_des.planned_vs_actual)

                blocked_recovery = sorted(set(recovery_df["id"]) - recovery_event_ids)
                next_event_time = None
                effective_next_epoch = float(next_epoch)
                expected_idle = False
                if blocked_recovery:
                    next_event_time = _estimate_next_event_time(
                        recovery_df,
                        current_time=current_time,
                        boundary=solver_boundary_base,
                        source_df=src,
                        already_executed=executed_ids,
                        disturbance_profile=disturbance_profile,
                        rot_delta_profile=rot_delta_profile,
                        applied_disturbances=applied_disturbances,
                        search_until=search_until,
                        seed=epoch_index,
                    )
                    expected_idle = (
                        next_event_time is not None
                        and next_event_time > current_time + 1e-9
                    )
                    if expected_idle and next_event_time >= next_epoch - 1e-9:
                        effective_next_epoch = float(next_event_time)

                if recovery_events or expected_idle:
                    boundary = _boundary_after_epoch(
                        solver_boundary_base,
                        recovery_events,
                        meta,
                        effective_next_epoch,
                        epoch_index + 1,
                        executed_ids,
                        committed_records,
                    )
                    boundaries.append(boundary)
                    recovery_schedule = recovery_df[
                        recovery_df["id"].isin(recovery_event_ids)
                    ].copy() if recovery_event_ids else recovery_df
                    combined_epoch_des = _epoch_result_from_events(
                        recovery_events, boundary, effective_next_epoch,
                    )
                    snapshot = EpochSnapshot(
                        epoch_index=epoch_index,
                        current_time=float(current_time),
                        next_epoch=float(effective_next_epoch),
                        freeze_end=float(freeze_end),
                        lookahead_end=float(lookahead_end),
                        boundary_before=boundary_before,
                        boundary_after=boundary,
                        planned_schedule=recovery_schedule,
                        epoch_result=combined_epoch_des,
                        executed_ids=tuple(sorted(executed_ids)),
                        committed_ids=tuple(sorted(committed_records.keys())),
                        planned_ids=tuple(),
                        future_ids=tuple(sorted(
                            fid for fid in all_ids if fid not in executed_ids
                            and fid not in committed_records
                        )),
                        solver_status="committed_recovery",
                        objective=None,
                        solve_time=0.0,
                        validation_errors=tuple(),
                        disturbance_applied=combined_epoch_des.disturbance_applied,
                        disturbed_flight_ids=tuple(combined_epoch_des.disturbed_flight_ids),
                        planned_vs_actual=dict(combined_epoch_des.planned_vs_actual),
                        changed_flight_ids=tuple(),
                    )
                    snapshots.append(snapshot)
                    logs.append({
                        "epoch": epoch_index,
                        "epoch_start": float(current_time),
                        "next_epoch": float(effective_next_epoch),
                        "freeze_end": float(freeze_end),
                        "lookahead_end": float(lookahead_end),
                        "n_executed": len(executed_ids),
                        "n_committed": len(committed_records),
                        "n_planned": 0,
                        "n_future": len(snapshot.future_ids),
                        "solver_status": "committed_recovery",
                        "objective": None,
                        "solve_time": 0.0,
                        "events_executed": len(recovery_events),
                        "disturbance_applied": combined_epoch_des.disturbance_applied,
                        "disturbed_flight_ids": tuple(combined_epoch_des.disturbed_flight_ids),
                        "changed_flight_ids": tuple(),
                        "blocked_committed_ids": tuple(blocked_recovery),
                        "next_meaningful_event_time": next_event_time,
                        "recovered_solver_status": solver_status,
                    })
                    no_progress_count = 0
                    current_time = effective_next_epoch
                    epoch_index += 1
                    continue

            final_df = _event_df(actual_events, meta)
            violation = _violation(
                "solver_failure",
                f"Solver failed at epoch {epoch_index}: {solver_status or 'returned None'}",
                epoch=epoch_index,
                solver_status=solver_status,
            )
            return _result(
                success=False, status="failed",
                termination_reason="solver_failure",
                src=src, final_schedule=final_df,
                actual_events=actual_events, snapshots=snapshots,
                boundaries=boundaries, logs=logs,
                violations=(violation,),
                all_disturbed_ids=all_disturbed_ids,
                all_planned_vs_actual=all_planned_vs_actual,
                all_changed_ids=all_changed_ids,
                disturbance_profile=disturbance_profile,
                freeze_horizon=freeze_horizon,
                lookahead_horizon=lookahead_horizon,
                rolling_step=rolling_step,
                policy=policy,
                wall_start=wall_start,
            )

        schedule = result["schedule"].copy()
        validation_errors = tuple(
            verify_rolling_schedule(
                schedule, wdf, boundary=sb,
                fixed_schedule=fixed_df,
            )
        )
        if validation_errors:
            final_df = _event_df(actual_events, meta)
            violations = tuple(_string_violation(v) for v in validation_errors)
            return _result(
                success=False, status="failed",
                termination_reason="solver_output_invalid",
                src=src, final_schedule=final_df,
                actual_events=actual_events, snapshots=snapshots,
                boundaries=boundaries, logs=logs,
                violations=violations,
                all_disturbed_ids=all_disturbed_ids,
                all_planned_vs_actual=all_planned_vs_actual,
                all_changed_ids=all_changed_ids,
                disturbance_profile=disturbance_profile,
                freeze_horizon=freeze_horizon,
                lookahead_horizon=lookahead_horizon,
                rolling_step=rolling_step,
                policy=policy,
                wall_start=wall_start,
            )

        planned_ids_before = tuple(sorted(
            fid for fid in schedule["id"]
            if fid not in executed_ids and fid not in committed_records
        ))
        scheduled_ids = set(schedule["id"])
        future_ids = tuple(sorted(
            fid for fid in all_ids
            if fid not in executed_ids
            and fid not in committed_records
            and fid not in scheduled_ids
        ))
        current_planned_times = {
            _np(row["id"]): float(row["scheduled_time"])
            for _, row in schedule.iterrows()
            if _np(row["id"]) in planned_ids_before
        }
        changed_ids = tuple()
        if all_disturbed_ids:
            changed_ids = tuple(sorted(
                fid for fid, scheduled_time in current_planned_times.items()
                if fid in previous_planned_times
                and abs(previous_planned_times[fid] - scheduled_time) > 0.5
            ))

        for _, row in schedule.iterrows():
            fid = _np(row["id"])
            if fid in executed_ids:
                continue
            if float(row["scheduled_time"]) < freeze_end:
                committed_records[fid] = _row_to_record(row)

        epoch_des = run_epoch(
            schedule,
            until=next_epoch,
            current_time=current_time,
            boundary=solver_boundary_base,
            source_df=src,
            noise_map={},
            seed=epoch_index,
            deterministic_rot=True,
            already_executed=executed_ids,
            disturbance_profile=disturbance_profile,
            rot_delta_profile=rot_delta_profile,
            applied_disturbances=applied_disturbances,
        )

        for event in epoch_des.flight_events:
            executed_ids.add(event.flight_id)
            committed_records.pop(event.flight_id, None)
            actual_events.append(event)
            event_records[event.flight_id] = _event_to_record(event, meta)
            if event.disturbance_delay != 0 or event.rot_delta != 0:
                applied_disturbances.add(event.flight_id)
                all_disturbed_ids.add(event.flight_id)
        all_planned_vs_actual.update(epoch_des.planned_vs_actual)
        all_changed_ids.update(changed_ids)

        effective_next_epoch = float(next_epoch)
        next_meaningful_event_time = None
        expected_idle = False
        if not epoch_des.flight_events:
            next_meaningful_event_time = _estimate_next_event_time(
                schedule,
                current_time=current_time,
                boundary=solver_boundary_base,
                source_df=src,
                already_executed=executed_ids,
                disturbance_profile=disturbance_profile,
                rot_delta_profile=rot_delta_profile,
                applied_disturbances=applied_disturbances,
                search_until=search_until,
                seed=epoch_index,
            )
            expected_idle = (
                next_meaningful_event_time is not None
                and next_meaningful_event_time > current_time + 1e-9
            )
            if expected_idle and next_meaningful_event_time >= next_epoch - 1e-9:
                effective_next_epoch = float(next_meaningful_event_time)

        combined_events = pre_epoch_events + list(epoch_des.flight_events)
        boundary = _boundary_after_epoch(
            boundary_before,
            combined_events,
            meta,
            effective_next_epoch,
            epoch_index + 1,
            executed_ids,
            committed_records,
        )
        boundaries.append(boundary)
        combined_epoch_des = _epoch_result_from_events(
            combined_events, boundary, effective_next_epoch,
        )
        if len(pre_epoch_schedule) > 0:
            snapshot_schedule = pd.concat(
                [pre_epoch_schedule, schedule], ignore_index=True
            ).drop_duplicates(subset=["id"], keep="first")
            snapshot_schedule = snapshot_schedule.sort_values(
                "scheduled_time"
            ).reset_index(drop=True)
        else:
            snapshot_schedule = schedule

        snapshot = EpochSnapshot(
            epoch_index=epoch_index,
            current_time=float(current_time),
            next_epoch=float(effective_next_epoch),
            freeze_end=float(freeze_end),
            lookahead_end=float(lookahead_end),
            boundary_before=boundary_before,
            boundary_after=boundary,
            planned_schedule=snapshot_schedule,
            epoch_result=combined_epoch_des,
            executed_ids=tuple(sorted(executed_ids)),
            committed_ids=tuple(sorted(committed_records.keys())),
            planned_ids=planned_ids_before,
            future_ids=future_ids,
            solver_status=result.get("status"),
            objective=result.get("objective"),
            solve_time=float(result.get("solve_time", 0.0)),
            validation_errors=tuple(),
            disturbance_applied=combined_epoch_des.disturbance_applied,
            disturbed_flight_ids=tuple(combined_epoch_des.disturbed_flight_ids),
            planned_vs_actual=dict(combined_epoch_des.planned_vs_actual),
            changed_flight_ids=changed_ids,
        )
        snapshots.append(snapshot)
        logs.append({
            "epoch": epoch_index,
            "epoch_start": float(current_time),
            "next_epoch": float(effective_next_epoch),
            "freeze_end": float(freeze_end),
            "lookahead_end": float(lookahead_end),
            "n_executed": len(executed_ids),
            "n_committed": len(committed_records),
            "n_planned": len(planned_ids_before),
            "n_future": len(future_ids),
            "solver_status": result.get("status"),
            "objective": result.get("objective"),
            "solve_time": result.get("solve_time", 0.0),
            "events_executed": len(combined_epoch_des.flight_events),
            "disturbance_applied": combined_epoch_des.disturbance_applied,
            "disturbed_flight_ids": tuple(combined_epoch_des.disturbed_flight_ids),
            "changed_flight_ids": changed_ids,
            "next_meaningful_event_time": next_meaningful_event_time,
        })

        if combined_epoch_des.flight_events or expected_idle:
            no_progress_count = 0
        else:
            no_progress_count += 1
        if no_progress_count >= no_progress_epoch_limit:
            final_df = _event_df(actual_events, meta)
            violation = _violation(
                "no_progress",
                f"No new executed flights for {no_progress_count} consecutive epoch(s)",
                epoch=epoch_index,
                current_time=float(current_time),
                next_epoch=float(effective_next_epoch),
            )
            return _result(
                success=False, status="failed",
                termination_reason="no_progress",
                src=src, final_schedule=final_df,
                actual_events=actual_events, snapshots=snapshots,
                boundaries=boundaries, logs=logs,
                violations=(violation,),
                all_disturbed_ids=all_disturbed_ids,
                all_planned_vs_actual=all_planned_vs_actual,
                all_changed_ids=all_changed_ids,
                disturbance_profile=disturbance_profile,
                freeze_horizon=freeze_horizon,
                lookahead_horizon=lookahead_horizon,
                rolling_step=rolling_step,
                policy=policy,
                wall_start=wall_start,
            )

        previous_planned_times = {
            fid: t for fid, t in current_planned_times.items()
            if fid not in executed_ids and fid not in committed_records
        }
        current_time = effective_next_epoch
        epoch_index += 1

    final_df = _event_df(actual_events, meta)
    violations = tuple(verify_global_actual_schedule(final_df, src, snapshots))
    if len(final_df) != len(all_ids):
        missing = sorted(all_ids - set(final_df["id"]))
        violations = violations + (
            _violation("coverage", f"Missing executed id(s): {missing}", missing_ids=missing),
        )
    if len(executed_ids) == len(all_ids) and not violations:
        success = True
        status = "completed"
        termination_reason = None
    elif epoch_index >= max_epochs and len(executed_ids) < len(all_ids):
        success = False
        status = "failed"
        termination_reason = "max_epoch_exceeded"
        violations = violations + (
            _violation(
                "max_epoch_exceeded",
                f"Max epochs exceeded: {epoch_index} >= {max_epochs}",
                epoch=epoch_index,
                max_epochs=max_epochs,
            ),
        )
    else:
        success = False
        status = "failed"
        termination_reason = "validation_failure" if violations else "partial"

    return _result(
        success=success,
        status=status,
        termination_reason=termination_reason,
        src=src,
        final_schedule=final_df,
        actual_events=actual_events,
        snapshots=snapshots,
        boundaries=boundaries,
        logs=logs,
        violations=violations,
        all_disturbed_ids=all_disturbed_ids,
        all_planned_vs_actual=all_planned_vs_actual,
        all_changed_ids=all_changed_ids,
        disturbance_profile=disturbance_profile,
        freeze_horizon=freeze_horizon,
        lookahead_horizon=lookahead_horizon,
        rolling_step=rolling_step,
        policy=policy,
        wall_start=wall_start,
    )
