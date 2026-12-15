"""
Three scheduling policies: FCFS (baseline), CPS-k (heuristic), MILP (optimal).

Phase 2B extension: boundary-aware solving with actual runway boundary
(RunwayBoundary) and fixed committed schedule (fixed_schedule).

When boundary=None and fixed_schedule=None, behaviour is identical to the
Phase 1 policies (backward compatible).
"""

from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from models.milp_solver import solve_milp
from models.state_models import BoundaryState, RunwayBoundary


# ── helpers ──────────────────────────────────────────────────────────────

def _sep(ci: str, cj: str) -> int:
    return cfg.RECAT_SAME_RWY.get((ci, cj), 80)


def _cross(op_i: str, op_j: str) -> int:
    return cfg.CROSS_RWY_SEP.get((op_i, op_j), 0)


def _boundary_to_last(rb: RunwayBoundary | None) -> dict | None:
    """Convert a RunwayBoundary to the 'last' dict used by _feasible_time.
    Returns None if the boundary is empty."""
    if rb is None or rb.is_empty():
        return None
    return {
        "recat": rb.last_recat,
        "operation": rb.last_operation_type,
        "time": rb.last_actual_start,
    }


def _normalize_np(v):
    """Convert numpy scalars to Python natives."""
    if isinstance(v, np.str_):
        return str(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _feasible_time(
    ac: dict,
    last_same_rwy: dict | None,
    last_cross_rwy: dict | None,
) -> float:
    """Earliest feasible time respecting wake, ROT and cross-runway.

    Separation is measured start-to-start (MODEL_CONTRACT.md §2).
    `last_*_rwy["time"]` is the predecessor's start time, NOT its release
    time.
    """
    t = float(ac["target"])

    if last_same_rwy is not None:
        wake = _sep(last_same_rwy["recat"], ac["recat"])
        rot = cfg.ROT_MEAN.get(last_same_rwy["recat"], 50)
        t = max(t, last_same_rwy["time"] + max(wake, rot))

    if last_cross_rwy is not None:
        cross = _cross(last_cross_rwy["operation"], ac["operation"])
        if cross > 0:
            t = max(t, last_cross_rwy["time"] + cross)

    t = max(t, ac["earliest"])
    t = min(t, ac["latest"])
    return t


def _sort_key_for_fcfs(ac: dict, fixed_times: dict[str, float]) -> tuple:
    """Sort key: fixed flights by committed_time, flexible by target.
    Fixed flights come before flexible on ties."""
    fid = ac["id"]
    if fid in fixed_times:
        return (float(fixed_times[fid]), 0)  # 0 = fixed (comes first)
    return (float(ac["target"]), 1)  # 1 = flexible


# ── FCFS ─────────────────────────────────────────────────────────────────

def solve_fcfs(
    df: pd.DataFrame,
    boundary: BoundaryState | None = None,
    fixed_schedule: pd.DataFrame | None = None,
) -> dict:
    """Sort by (committed_time for fixed, target for flexible), assign
    greedily respecting all constraints.

    Phase 2B: fixed flights are placed as anchors at their committed time
    (processed in chronological order before flexible flights on ties).
    Flexible flights respect separation from ALL predecessors (fixed +
    flexible) on the same runway and cross-runway.
    """
    sorted_df = df.sort_values("target").reset_index(drop=True)

    # Initialize 'last' from boundary.
    last = {"25R": None, "25L": None}
    if boundary is not None:
        for rwy_key in ("25R", "25L"):
            last[rwy_key] = _boundary_to_last(boundary.runway_boundary(rwy_key))

    # Build fixed-time lookup.
    fixed_times: dict[str, float] = {}
    if fixed_schedule is not None and len(fixed_schedule) > 0:
        for _, row in fixed_schedule.iterrows():
            fixed_times[_normalize_np(row["id"])] = float(row["scheduled_time"])

    # Sort by (committed_time for fixed, target for flexible), fixed first on ties.
    records = sorted_df.to_dict("records")
    records.sort(key=lambda ac: _sort_key_for_fcfs(ac, fixed_times))

    rows = []
    for ac in records:
        ac = {k: _normalize_np(v) for k, v in ac.items()}
        r = ac["runway"]
        other_rwy = "25L" if r == "25R" else "25R"

        if ac["id"] in fixed_times:
            # Fixed (committed) flight: use committed time.
            t = fixed_times[ac["id"]]
        else:
            t = _feasible_time(
                ac,
                last_same_rwy=last[r],
                last_cross_rwy=last[other_rwy],
            )

        entry = {
            "id": ac["id"],
            "recat": ac["recat"],
            "operation": ac["operation"],
            "runway": r,
            "target": ac["target"],
            "scheduled_time": round(t, 1),
            "delay": round(max(0, t - ac["target"]), 1),
        }
        rows.append(entry)
        last[r] = {"recat": ac["recat"], "operation": ac["operation"], "time": t}

    sched = pd.DataFrame(rows).sort_values("scheduled_time").reset_index(drop=True)
    total_delay = sched["delay"].sum()

    # When fixed_schedule is provided, self-verify and return None if the
    # heuristic produced violations (don't return a known-violating schedule).
    if fixed_schedule is not None and len(fixed_schedule) > 0:
        from models.milp_solver import verify_rolling_schedule
        self_errs = verify_rolling_schedule(sched, df, boundary=boundary,
                                            fixed_schedule=fixed_schedule)
        if self_errs:
            return None  # FCFS couldn't find a feasible schedule with anchors

    return {
        "schedule": sched,
        "objective": round(total_delay, 1),
        "status": "FCFS",
        "solve_time": 0.0,
    }


# ── CPS-k ────────────────────────────────────────────────────────────────

def _schedule_sequence(
    order: list[dict],
    boundary: BoundaryState | None = None,
    fixed_times: dict[str, float] | None = None,
) -> tuple[list[dict], float]:
    """Evaluate a given sequence → (scheduled list, total_delay).

    Phase 2B: initial 'last' state from boundary; fixed flights use their
    committed time and are placed as anchors. The order list is processed
    in the given sequence; fixed flights are always placed at their
    committed time regardless of position.
    """
    last = {"25R": None, "25L": None}
    if boundary is not None:
        for rwy_key in ("25R", "25L"):
            last[rwy_key] = _boundary_to_last(boundary.runway_boundary(rwy_key))
    ft = fixed_times or {}

    result = []
    total_delay = 0.0
    for ac in order:
        ac = {k: _normalize_np(v) for k, v in ac.items()}
        r = ac["runway"]
        other = "25L" if r == "25R" else "25R"
        if ac["id"] in ft:
            t = ft[ac["id"]]
        else:
            t = _feasible_time(ac, last[r], last[other])
        delay = max(0, t - ac["target"])
        total_delay += delay
        result.append({**ac, "scheduled_time": round(t, 1), "delay": round(delay, 1)})
        last[r] = {"recat": ac["recat"], "operation": ac["operation"], "time": t}

    return result, total_delay


def solve_cps(
    df: pd.DataFrame,
    k: int = cfg.DEFAULT_CPS_K,
    max_iter: int = 200,
    boundary: BoundaryState | None = None,
    fixed_schedule: pd.DataFrame | None = None,
) -> dict:
    """Constrained Position Shifting: pairwise swaps within ±k positions.

    Phase 2B: fixed (committed) flights are NOT swapped. Only flexible
    flights within ±k positions of each other can be swapped. The boundary
    provides the initial runway state. The initial order uses
    (committed_time for fixed, target for flexible), fixed first on ties.
    """
    sorted_df = df.sort_values("target").reset_index(drop=True)
    records = sorted_df.to_dict("records")
    fcfs_pos = {r["id"]: i for i, r in enumerate(records)}

    fixed_times: dict[str, float] = {}
    fixed_ids: set[str] = set()
    if fixed_schedule is not None and len(fixed_schedule) > 0:
        for _, row in fixed_schedule.iterrows():
            fid = _normalize_np(row["id"])
            fixed_times[fid] = float(row["scheduled_time"])
            fixed_ids.add(fid)

    # Initial order: sort by (committed_time for fixed, target for flexible).
    records.sort(key=lambda ac: _sort_key_for_fcfs(ac, fixed_times))
    best_order = list(records)
    _, best_cost = _schedule_sequence(best_order, boundary=boundary,
                                      fixed_times=fixed_times)

    improved = True
    iteration = 0
    while improved and iteration < max_iter:
        improved = False
        iteration += 1
        for i in range(len(best_order) - 1):
            for j in range(i + 1, min(i + k + 1, len(best_order))):
                a, b = best_order[i], best_order[j]
                # Don't swap fixed (committed) flights.
                if a["id"] in fixed_ids or b["id"] in fixed_ids:
                    continue
                if abs(fcfs_pos[a["id"]] - j) > k or abs(fcfs_pos[b["id"]] - i) > k:
                    continue

                trial = list(best_order)
                trial[i], trial[j] = trial[j], trial[i]
                _, trial_cost = _schedule_sequence(trial, boundary=boundary,
                                                   fixed_times=fixed_times)

                if trial_cost < best_cost - 0.1:
                    best_order = trial
                    best_cost = trial_cost
                    improved = True
                    break
            if improved:
                break

    scheduled, total_delay = _schedule_sequence(best_order, boundary=boundary,
                                                fixed_times=fixed_times)
    sched = pd.DataFrame(scheduled).sort_values("scheduled_time").reset_index(drop=True)

    # When fixed_schedule is provided, self-verify and return None if the
    # heuristic produced violations.
    if fixed_schedule is not None and len(fixed_schedule) > 0:
        from models.milp_solver import verify_rolling_schedule
        self_errs = verify_rolling_schedule(sched, df, boundary=boundary,
                                            fixed_schedule=fixed_schedule)
        if self_errs:
            return None

    return {
        "schedule": sched,
        "objective": round(total_delay, 1),
        "status": f"CPS-{k}",
        "solve_time": 0.0,
    }


# ── MILP wrapper ─────────────────────────────────────────────────────────

def solve_milp_policy(df: pd.DataFrame, **kwargs) -> dict | None:
    return solve_milp(df, **kwargs)


# ── Dispatcher ───────────────────────────────────────────────────────────

# kwargs accepted by each policy (beyond boundary and fixed_schedule).
_MILP_KWARGS = {"time_limit", "warm_start", "cps_limit"}
_CPS_KWARGS = {"k", "max_iter"}
_FCFS_KWARGS: set[str] = set()


def get_schedule(df: pd.DataFrame, policy: str, **kwargs) -> dict | None:
    """Unified dispatcher. Filters kwargs per policy so that e.g.
    `time_limit` is only passed to MILP, `k`/`max_iter` only to CPS."""
    # Extract Phase 2B kwargs (common to all policies that accept them).
    boundary = kwargs.pop("boundary", None)
    fixed_schedule = kwargs.pop("fixed_schedule", None)

    if policy == "FCFS":
        # FCFS does not accept any extra kwargs beyond boundary/fixed_schedule.
        # Ignore any remaining kwargs that are not in _FCFS_KWARGS.
        accepted = {k: v for k, v in kwargs.items() if k in _FCFS_KWARGS}
        return solve_fcfs(df, boundary=boundary, fixed_schedule=fixed_schedule,
                          **accepted)
    elif policy.startswith("CPS"):
        accepted = {k: v for k, v in kwargs.items() if k in _CPS_KWARGS}
        return solve_cps(df, boundary=boundary, fixed_schedule=fixed_schedule,
                         **accepted)
    elif policy == "MILP":
        accepted = {k: v for k, v in kwargs.items() if k in _MILP_KWARGS}
        return solve_milp_policy(df, boundary=boundary,
                                 fixed_schedule=fixed_schedule, **accepted)
    else:
        raise ValueError(f"Unknown policy: {policy}")
