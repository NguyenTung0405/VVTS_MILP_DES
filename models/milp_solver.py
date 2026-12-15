"""
MILP formulation for VVTS dependent-parallel runway scheduling.

Phase 2B extension: boundary-aware solving with actual runway boundary
(RunwayBoundary) and fixed committed schedule (fixed_schedule).

When boundary=None and fixed_schedule=None, behaviour is identical to the
Phase 1 formulation (backward compatible).

Fixed vs spec:
  - x_ir removed: segregated mode makes runway assignment a constant, not a variable.
  - z_ij added explicitly: binary for cross-runway ordering between ARR(25R) and DEP(25L).
"""

from __future__ import annotations
import os, sys, tempfile, math, shutil
from enum import Enum
from pathlib import Path

if sys.platform == "win32":
    # CBC command strings are split by whitespace inside PuLP. Keep temp
    # paths away from the user profile because this Windows account contains
    # a space in its name.
    _tmp = Path("C:/tmp/pulp_cbc")
    _tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(_tmp)
    os.environ["TEMP"] = str(_tmp)

import pulp
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from models.state_models import (
    BoundaryState,
    RunwayBoundary,
    validate_boundary_state,
    validate_runway_boundary,
)
from models.runtime_resources import resolve_cbc_path


class SolverStatus(Enum):
    OPTIMAL = "optimal"
    FEASIBLE = "feasible_timeout"
    INFEASIBLE = "infeasible"
    NO_SOLUTION = "no_solution"


def _make_cbc_solver(
    time_limit: int,
    warm_start: bool,
    keep_files: bool,
):
    cbc = resolve_cbc_path()
    if cbc.source == "bundled":
        if not cbc.ok:
            raise FileNotFoundError(cbc.error or "Bundled CBC not found")
        return pulp.COIN_CMD(
            path=str(cbc.path),
            msg=0,
            timeLimit=time_limit,
            warmStart=warm_start,
            keepFiles=keep_files,
        )
    return pulp.PULP_CBC_CMD(
        msg=0,
        timeLimit=time_limit,
        warmStart=warm_start,
        keepFiles=keep_files,
    )


def _get_sep(ci: str, cj: str) -> int:
    return cfg.RECAT_SAME_RWY.get((ci, cj), 80)


def _get_cross_sep(op_i: str, op_j: str) -> int:
    return cfg.CROSS_RWY_SEP.get((op_i, op_j), 0)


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


def _classify_solver_status(pulp_status: int, solution_status: int | None) -> SolverStatus:
    """Map PuLP/CBC status to the project's explicit termination status.

    CBC reports a time-limit run with an incumbent as PuLP status
    ``Optimal`` and solution status ``IntegerFeasible``. Treat that as a
    feasible timeout, not as proven optimal.
    """
    if pulp_status == pulp.LpStatusOptimal:
        if solution_status == getattr(pulp, "LpSolutionIntegerFeasible", 2):
            return SolverStatus.FEASIBLE
        return SolverStatus.OPTIMAL
    if pulp_status == pulp.LpStatusInfeasible:
        return SolverStatus.INFEASIBLE
    return SolverStatus.NO_SOLUTION


def _validate_input_df(df: pd.DataFrame) -> list[str]:
    """Validate the input DataFrame before solving."""
    errs: list[str] = []
    if df is None or len(df) == 0:
        errs.append("input df is empty/None")
        return errs
    required = ("id", "recat", "operation", "runway",
                "earliest", "target", "latest")
    missing = [c for c in required if c not in df.columns]
    if missing:
        errs.append(f"input df missing required columns: {missing}")
        return errs
    ids = list(df["id"])
    if len(ids) != len(set(ids)):
        dup = {x for x in ids if ids.count(x) > 1}
        errs.append(f"input df has duplicate id(s): {sorted(dup)}")
    return errs


def _validate_fixed_schedule(df: pd.DataFrame,
                             fixed_schedule: pd.DataFrame) -> list[str]:
    """Validate the fixed (committed) schedule against the input df.

    Checks: duplicate IDs, unknown IDs, NaN/inf/non-numeric scheduled_time,
    scheduled_time outside [earliest, latest], metadata mismatch (recat,
    operation, runway, target) between fixed_schedule and input df.
    """
    errs: list[str] = []
    if fixed_schedule is None or len(fixed_schedule) == 0:
        return errs
    if "id" not in fixed_schedule.columns:
        errs.append("fixed_schedule missing 'id' column")
        return errs
    if "scheduled_time" not in fixed_schedule.columns:
        errs.append("fixed_schedule missing 'scheduled_time' column")
        return errs
    input_ids = set(df["id"])
    fixed_ids = list(fixed_schedule["id"])
    fixed_set = set(fixed_ids)
    if len(fixed_ids) != len(fixed_set):
        dup = {x for x in fixed_ids if fixed_ids.count(x) > 1}
        errs.append(f"fixed_schedule has duplicate id(s): {sorted(dup)}")
    unknown = fixed_set - input_ids
    if unknown:
        errs.append(f"fixed_schedule has id(s) not in input df: {sorted(unknown)}")
    st = pd.to_numeric(fixed_schedule["scheduled_time"], errors="coerce")
    bad = st.isna() | st.isin([float("inf"), float("-inf")])
    if bad.any():
        ids = fixed_schedule.loc[bad, "id"].tolist()
        errs.append(f"fixed_schedule has NaN/inf/non-numeric scheduled_time for id(s): {ids}")
    # Check scheduled_time within [earliest, latest] for each fixed flight.
    earliest = dict(zip(df["id"], df["earliest"]))
    latest = dict(zip(df["id"], df["latest"]))
    recat_map = dict(zip(df["id"], df["recat"]))
    op_map = dict(zip(df["id"], df["operation"]))
    rwy_map = dict(zip(df["id"], df["runway"]))
    target_map = dict(zip(df["id"], df["target"]))
    for _, row in fixed_schedule.iterrows():
        fid = _normalize_np(row["id"])
        if fid not in earliest:
            continue
        t = float(row["scheduled_time"])
        if t < earliest[fid] - 0.5 or t > latest[fid] + 0.5:
            errs.append(
                f"fixed_schedule scheduled_time {t} for {fid!r} outside "
                f"[earliest={earliest[fid]}, latest={latest[fid]}]")
        # Metadata mismatch checks (only if columns exist in fixed_schedule).
        if "recat" in fixed_schedule.columns:
            fr = _normalize_np(row["recat"])
            if fr != recat_map.get(fid):
                errs.append(
                    f"fixed_schedule recat mismatch for {fid!r}: "
                    f"fixed={fr} vs input={recat_map.get(fid)}")
        if "operation" in fixed_schedule.columns:
            fo = _normalize_np(row["operation"])
            if fo != op_map.get(fid):
                errs.append(
                    f"fixed_schedule operation mismatch for {fid!r}: "
                    f"fixed={fo} vs input={op_map.get(fid)}")
        if "runway" in fixed_schedule.columns:
            frw = _normalize_np(row["runway"])
            if frw != rwy_map.get(fid):
                errs.append(
                    f"fixed_schedule runway mismatch for {fid!r}: "
                    f"fixed={frw} vs input={rwy_map.get(fid)}")
        if "target" in fixed_schedule.columns:
            ft = _normalize_np(row["target"])
            if float(ft) != float(target_map.get(fid)):
                errs.append(
                    f"fixed_schedule target mismatch for {fid!r}: "
                    f"fixed={ft} vs input={target_map.get(fid)}")
    return errs


def _validate_boundary(boundary: BoundaryState,
                       input_ids: set[str]) -> list[str]:
    """Validate the boundary state for solver use."""
    errs: list[str] = []
    if boundary is None:
        return errs
    errs += validate_boundary_state(boundary, input_ids=input_ids)
    for key, rb in boundary.runway_boundaries.items():
        errs += validate_runway_boundary(rb)
    return errs


def solve_milp(
    df: pd.DataFrame,
    time_limit: int = cfg.CBC_TIME_LIMIT,
    cps_limit: int | None = None,
    warm_start: bool = True,
    boundary: BoundaryState | None = None,
    fixed_schedule: pd.DataFrame | None = None,
) -> dict | None:
    """
    Solve the MILP runway scheduling problem.

    Phase 2B parameters:
      boundary:       BoundaryState with actual runway boundaries. Non-empty
                      RunwayBoundary entries add start-to-start separation
                      lower bounds for the first flight(s) on each runway.
                      runway_release_time is NOT used as a separation
                      reference.
      fixed_schedule: DataFrame with columns id, scheduled_time (and
                      optionally recat/operation/runway/target). Fixed
                      (committed) flights get t_i == scheduled_time and
                      participate in separation constraints with flexible
                      flights.

    When both are None, behaviour is identical to the Phase 1 formulation.

    Returns dict with keys: schedule (DataFrame), objective, status,
    solve_time, or None if infeasible / error.
    """
    # ── Validate input df ──────────────────────────────────────────────
    ierr = _validate_input_df(df)
    if ierr:
        raise ValueError("Input validation failed: " + "; ".join(ierr))

    input_ids = set(df["id"])

    # ── Validate Phase 2B inputs ────────────────────────────────────────
    if fixed_schedule is not None and len(fixed_schedule) > 0:
        ferr = _validate_fixed_schedule(df, fixed_schedule)
        if ferr:
            raise ValueError("Fixed schedule validation failed: "
                             + "; ".join(ferr))
    if boundary is not None:
        berr = _validate_boundary(boundary, input_ids)
        if berr:
            raise ValueError("Boundary validation failed: "
                             + "; ".join(berr))

    # Build fixed-time lookup.
    fixed_times: dict[str, float] = {}
    if fixed_schedule is not None and len(fixed_schedule) > 0:
        for _, row in fixed_schedule.iterrows():
            fixed_times[row["id"]] = float(row["scheduled_time"])

    n = len(df)
    ids = list(df["id"])
    recat = dict(zip(df["id"], df["recat"]))
    op = dict(zip(df["id"], df["operation"]))
    rwy = dict(zip(df["id"], df["runway"]))
    earliest = dict(zip(df["id"], df["earliest"]))
    target = dict(zip(df["id"], df["target"]))
    latest = dict(zip(df["id"], df["latest"]))
    weight = dict(zip(df["id"], df.get("weight", pd.Series(1.0, index=df.index))))

    prob = pulp.LpProblem("VVTS_RWY_Schedule", pulp.LpMinimize)

    # ── Decision variables ──────────────────────────────────────────────
    t = {i: pulp.LpVariable(f"t_{i}", lowBound=earliest[i], upBound=latest[i])
         for i in ids}
    d = {i: pulp.LpVariable(f"d_{i}", lowBound=0) for i in ids}

    # y_ij: i before j on SAME runway (only for pairs sharing a runway)
    same_pairs = [(i, j) for idx_i, i in enumerate(ids)
                  for j in ids[idx_i + 1:] if rwy[i] == rwy[j]]
    y = {}
    for i, j in same_pairs:
        y[(i, j)] = pulp.LpVariable(f"y_{i}_{j}", cat="Binary")

    # z_ij: cross-runway ordering (ARR on 25R vs DEP on 25L)
    cross_pairs = [(i, j) for i in ids for j in ids
                   if i != j and op[i] != op[j]]
    z = {}
    for i, j in cross_pairs:
        if (i, j) not in z and (j, i) not in z:
            z[(i, j)] = pulp.LpVariable(f"z_{i}_{j}", cat="Binary")

    # ── Objective: minimise total weighted delay ────────────────────────
    prob += pulp.lpSum(weight[i] * d[i] for i in ids)

    # ── Constraints ─────────────────────────────────────────────────────

    # Big-M must be larger than the maximum possible time difference so
    # disjunctive constraints can be properly relaxed. Use a data-dependent
    # value that is always large enough (cfg.BIG_M may be too small for
    # long horizons).
    max_time_span = float(max(latest.values())) - float(min(earliest.values())) + 1000
    M = max(cfg.BIG_M, max_time_span)

    for i in ids:
        # (b) delay definition: d_i >= t_i - target_i
        prob += d[i] >= t[i] - target[i], f"delay_def_{i}"

    # ── Fixed (committed) flights: t_i == fixed_time ────────────────────
    for i in ids:
        if i in fixed_times:
            prob += t[i] == fixed_times[i], f"fixed_time_{i}"

    # (c) Wake separation — same runway (between ALL pairs, fixed+flexible)
    for i, j in same_pairs:
        sep_ij = max(_get_sep(recat[i], recat[j]), cfg.ROT_MEAN.get(recat[i], 50))
        sep_ji = max(_get_sep(recat[j], recat[i]), cfg.ROT_MEAN.get(recat[j], 50))

        # if y_ij=1 → i before j → t_j >= t_i + sep_ij
        prob += t[j] >= t[i] + sep_ij - M * (1 - y[(i, j)]), f"wake_fwd_{i}_{j}"
        # if y_ij=0 → j before i → t_i >= t_j + sep_ji
        prob += t[i] >= t[j] + sep_ji - M * y[(i, j)], f"wake_bwd_{i}_{j}"

    # (d) Cross-runway separation (between ALL pairs, fixed+flexible)
    for i, j in z:
        cross_sep_ij = _get_cross_sep(op[i], op[j])
        cross_sep_ji = _get_cross_sep(op[j], op[i])
        zvar = z[(i, j)]

        if cross_sep_ij > 0:
            prob += t[j] >= t[i] + cross_sep_ij - M * (1 - zvar), f"cross_fwd_{i}_{j}"
        if cross_sep_ji > 0:
            prob += t[i] >= t[j] + cross_sep_ji - M * zvar, f"cross_bwd_{i}_{j}"

    # ── Phase 2B: Actual runway boundary constraints ────────────────────
    # For each non-empty RunwayBoundary, ALL flights on that runway must
    # satisfy same-runway start-to-start separation from the boundary's
    # last_actual_start (the boundary is always the leader, before the
    # window). Cross-runway separation applies to flights on the OTHER
    # runway with opposite operation.
    if boundary is not None:
        for rwy_key, rb in boundary.runway_boundaries.items():
            if rb.is_empty():
                continue
            rot_prev = cfg.ROT_MEAN.get(rb.last_recat, 50)
            # Same-runway: every flight j on rwy_key must satisfy
            # t_j >= rb.last_actual_start + max(wake(rb.last_recat, recat[j]),
            #                                   rot_prev)
            for j in ids:
                if rwy.get(j) != rwy_key:
                    continue
                wake = _get_sep(rb.last_recat, recat[j])
                sep = max(wake, rot_prev)
                prob += (t[j] >= rb.last_actual_start + sep,
                         f"boundary_same_{rwy_key}_{j}")
            # Cross-runway: every flight j on the OTHER runway with opposite
            # operation must satisfy cross separation from the boundary.
            other_rwy = "25L" if rwy_key == "25R" else "25R"
            cross = _get_cross_sep(rb.last_operation_type, None)
            for j in ids:
                if rwy.get(j) != other_rwy:
                    continue
                cross_sep = _get_cross_sep(rb.last_operation_type, op[j])
                if cross_sep > 0:
                    prob += (t[j] >= rb.last_actual_start + cross_sep,
                             f"boundary_cross_{rwy_key}_{j}")

    # (f) CPS constraint — optional
    if cps_limit is not None:
        fcfs_order = df.sort_values("target")["id"].tolist()
        fcfs_pos = {ac: pos for pos, ac in enumerate(fcfs_order)}
        for i, j in same_pairs:
            if abs(fcfs_pos[i] - fcfs_pos[j]) > cps_limit:
                if fcfs_pos[i] < fcfs_pos[j]:
                    prob += y[(i, j)] == 1, f"cps_fix_{i}_{j}"
                else:
                    prob += y[(i, j)] == 0, f"cps_fix_{i}_{j}"

    # ── Warm-start from FCFS ────────────────────────────────────────────
    if warm_start:
        sorted_ids = df.sort_values("target")["id"].tolist()
        for i, j in same_pairs:
            if sorted_ids.index(i) < sorted_ids.index(j):
                y[(i, j)].setInitialValue(1)
            else:
                y[(i, j)].setInitialValue(0)
        for i, j in z:
            if target[i] <= target[j]:
                z[(i, j)].setInitialValue(1)
            else:
                z[(i, j)].setInitialValue(0)

    # ── Solve ───────────────────────────────────────────────────────────
    solver_keep_files = bool(warm_start and sys.platform == "win32")
    solver_tmpdir = None
    original_problem_name = prob.name
    if solver_keep_files:
        solver_tmpdir = tempfile.mkdtemp(prefix="vvts_cbc_", dir=str(_tmp))
        prob.name = str(Path(solver_tmpdir) / "VVTS_RWY_Schedule")

    solver = _make_cbc_solver(
        time_limit=time_limit,
        warm_start=warm_start,
        # On Windows PuLP requires keepFiles=True for warm-start. Use a
        # unique temp problem prefix so CBC artefacts never collide in cwd.
        keep_files=solver_keep_files,
    )

    import time
    t0 = time.perf_counter()
    try:
        prob.solve(solver)
    finally:
        prob.name = original_problem_name
        if solver_tmpdir is not None:
            shutil.rmtree(solver_tmpdir, ignore_errors=True)
    solve_time = time.perf_counter() - t0

    pulp_status_code = prob.status
    solution_status_code = getattr(prob, "sol_status", None)
    solver_status = _classify_solver_status(pulp_status_code, solution_status_code)
    if solver_status not in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE):
        return None

    # ── Extract schedule ────────────────────────────────────────────────
    rows = []
    for i in ids:
        scheduled = pulp.value(t[i])
        delay = pulp.value(d[i])
        rows.append({
            "id": i,
            "recat": recat[i],
            "operation": op[i],
            "runway": rwy[i],
            "target": target[i],
            "scheduled_time": round(scheduled, 1),
            "delay": round(max(0, delay), 1),
        })

    sched_df = pd.DataFrame(rows).sort_values("scheduled_time").reset_index(drop=True)
    return {
        "schedule": sched_df,
        "objective": round(pulp.value(prob.objective), 1),
        "status": solver_status.value,
        "solve_time": round(solve_time, 3),
        "n_variables": prob.numVariables(),
        "n_constraints": prob.numConstraints(),
        "pulp_status": pulp.LpStatus.get(pulp_status_code, "Unknown"),
        "solution_status": pulp.LpSolution.get(solution_status_code, "Unknown"),
        "termination_reason": solver_status.value,
    }


def verify_schedule(result: dict, df: pd.DataFrame, tol: float = 0.5) -> list[str]:
    """Check all constraints are satisfied. Returns list of violations.

    Phase 1 verifier — unchanged. (Note: the cross-runway check here uses
    `gap > 0` which does NOT flag gap=0; the Phase 2B verifier
    `verify_rolling_schedule` fixes this.)
    """
    sched = result["schedule"]
    violations = []
    lookup = {r["id"]: r for _, r in sched.iterrows()}
    recat = dict(zip(df["id"], df["recat"]))
    op_map = dict(zip(df["id"], df["operation"]))

    sched_sorted = sched.sort_values("scheduled_time")
    ids_by_rwy = {}
    for _, row in sched_sorted.iterrows():
        ids_by_rwy.setdefault(row["runway"], []).append(row["id"])

    # Same-runway wake + ROT
    for rwy_id, ac_list in ids_by_rwy.items():
        for k in range(len(ac_list) - 1):
            i, j = ac_list[k], ac_list[k + 1]
            ti = lookup[i]["scheduled_time"]
            tj = lookup[j]["scheduled_time"]
            req = max(_get_sep(recat[i], recat[j]), cfg.ROT_MEAN.get(recat[i], 50))
            if tj - ti < req - tol:
                violations.append(
                    f"Wake/ROT: {i}→{j} on {rwy_id}: gap={tj-ti:.1f}s < {req}s"
                )

    # Cross-runway
    arr_ids = [ac for ac in lookup if op_map[ac] == "ARR"]
    dep_ids = [ac for ac in lookup if op_map[ac] == "DEP"]
    for a in arr_ids:
        for dep in dep_ids:
            ta = lookup[a]["scheduled_time"]
            td = lookup[dep]["scheduled_time"]
            gap = abs(td - ta)
            if ta <= td:
                req = cfg.CROSS_RWY_SEP.get(("ARR", "DEP"), 0)
            else:
                req = cfg.CROSS_RWY_SEP.get(("DEP", "ARR"), 0)
            if gap < req - tol and gap > 0:
                violations.append(
                    f"Cross-RWY: {a}(ARR)↔{dep}(DEP): gap={gap:.1f}s < {req}s"
                )

    return violations


def verify_rolling_schedule(
    schedule: pd.DataFrame,
    df: pd.DataFrame,
    boundary: BoundaryState | None = None,
    fixed_schedule: pd.DataFrame | None = None,
    tol: float = 0.5,
) -> list[str]:
    """Phase 2B verifier: check combined rolling-horizon schedule.

    Checks:
      - exact ID coverage (every input id appears exactly once);
      - no duplicate IDs;
      - time windows (earliest <= scheduled_time <= latest);
      - same-runway start-to-start wake/ROT separation;
      - cross-runway start-to-start separation (gap=0 IS a violation when
        required separation > 0, unlike verify_schedule);
      - actual runway boundary constraints (first flight on each runway vs
        boundary last_actual_start);
      - fixed committed times (committed flights keep their scheduled_time).

    Does NOT use runway_release_time as a separation reference.

    Returns a list of human-readable violation strings (empty == valid).
    """
    violations: list[str] = []

    # ── ID coverage ─────────────────────────────────────────────────────
    input_ids = set(df["id"])
    sched_ids = list(schedule["id"])
    sched_set = set(sched_ids)
    if len(sched_ids) != len(sched_set):
        dup = {x for x in sched_ids if sched_ids.count(x) > 1}
        violations.append(f"Duplicate id(s) in schedule: {sorted(dup)}")
    missing = input_ids - sched_set
    if missing:
        violations.append(f"Missing id(s) from schedule: {sorted(missing)}")
    extra = sched_set - input_ids
    if extra:
        violations.append(f"Unknown id(s) in schedule: {sorted(extra)}")

    lookup = {r["id"]: r for _, r in schedule.iterrows()}
    recat = dict(zip(df["id"], df["recat"]))
    op_map = dict(zip(df["id"], df["operation"]))
    rwy_map = dict(zip(df["id"], df["runway"]))
    earliest = dict(zip(df["id"], df["earliest"]))
    latest = dict(zip(df["id"], df["latest"]))

    # ── Metadata output vs input (authoritative) ─────────────────────────
    target_map = dict(zip(df["id"], df["target"]))
    for _, row in schedule.iterrows():
        fid = row["id"]
        if fid not in input_ids:
            continue
        for mcol, amap in [("recat", recat), ("operation", op_map),
                           ("runway", rwy_map), ("target", target_map)]:
            if mcol in schedule.columns:
                sv = _normalize_np(row[mcol])
                av = _normalize_np(amap[fid])
                if mcol == "target":
                    if float(sv) != float(av):
                        violations.append(
                            f"Metadata mismatch: {fid!r} output {mcol}={sv} "
                            f"!= input {mcol}={av}")
                elif sv != av:
                    violations.append(
                        f"Metadata mismatch: {fid!r} output {mcol}={sv} "
                        f"!= input {mcol}={av}")

    # ── Time windows ────────────────────────────────────────────────────
    for _, row in schedule.iterrows():
        fid = row["id"]
        if fid not in earliest:
            continue
        t = float(row["scheduled_time"])
        if t < earliest[fid] - tol or t > latest[fid] + tol:
            violations.append(
                f"Time window: {fid!r} scheduled_time {t} outside "
                f"[{earliest[fid]}, {latest[fid]}]")

    # ── Same-runway wake + ROT (start-to-start) ─────────────────────────
    sched_sorted = schedule.sort_values("scheduled_time")
    ids_by_rwy: dict[str, list[str]] = {}
    for _, row in sched_sorted.iterrows():
        ids_by_rwy.setdefault(row["runway"], []).append(row["id"])

    for rwy_id, ac_list in ids_by_rwy.items():
        for k in range(len(ac_list) - 1):
            i, j = ac_list[k], ac_list[k + 1]
            ti = lookup[i]["scheduled_time"]
            tj = lookup[j]["scheduled_time"]
            req = max(_get_sep(recat[i], recat[j]),
                      cfg.ROT_MEAN.get(recat[i], 50))
            if tj - ti < req - tol:
                violations.append(
                    f"Wake/ROT: {i}→{j} on {rwy_id}: gap={tj-ti:.1f}s < {req}s"
                )

    # ── Cross-runway separation (start-to-start, gap=0 IS violation) ────
    arr_ids = [ac for ac in lookup if op_map.get(ac) == "ARR"]
    dep_ids = [ac for ac in lookup if op_map.get(ac) == "DEP"]
    for a in arr_ids:
        for dep in dep_ids:
            ta = lookup[a]["scheduled_time"]
            td = lookup[dep]["scheduled_time"]
            if ta <= td:
                req = cfg.CROSS_RWY_SEP.get(("ARR", "DEP"), 0)
            else:
                req = cfg.CROSS_RWY_SEP.get(("DEP", "ARR"), 0)
            if req > 0:
                gap = td - ta if td >= ta else ta - td
                # gap is |td - ta|; but the required separation depends on
                # ordering. If ta <= td, req = CROSS[ARR,DEP], need td-ta >= req.
                # If ta > td, req = CROSS[DEP,ARR], need ta-td >= req.
                if ta <= td:
                    actual_gap = td - ta
                else:
                    actual_gap = ta - td
                if actual_gap < req - tol:
                    violations.append(
                        f"Cross-RWY: {a}(ARR)↔{dep}(DEP): "
                        f"gap={actual_gap:.1f}s < {req}s")

    # ── Actual runway boundary constraints ──────────────────────────────
    if boundary is not None:
        executed_ids = set(boundary.executed_flight_ids) if hasattr(boundary, "executed_flight_ids") else set()
        for rwy_key, rb in boundary.runway_boundaries.items():
            if rb.is_empty():
                continue
            rot_prev = cfg.ROT_MEAN.get(rb.last_recat, 50)
            for fid in schedule["id"]:
                if fid not in input_ids:
                    continue
                if fid in executed_ids:
                    continue
                if rwy_map.get(fid) != rwy_key:
                    continue
                wake = _get_sep(rb.last_recat, recat[fid])
                sep = max(wake, rot_prev)
                t_fid = float(lookup[fid]["scheduled_time"])
                if t_fid < rb.last_actual_start + sep - tol:
                    violations.append(
                        f"Boundary same-rwy: {fid!r} on {rwy_key} "
                        f"t={t_fid} < last_actual_start({rb.last_actual_start})"
                        f" + sep({sep}) = {rb.last_actual_start + sep}")
            other_rwy = "25L" if rwy_key == "25R" else "25R"
            for fid in schedule["id"]:
                if fid not in input_ids:
                    continue
                if fid in executed_ids:
                    continue
                if rwy_map.get(fid) != other_rwy:
                    continue
                cross_sep = _get_cross_sep(rb.last_operation_type, op_map[fid])
                if cross_sep > 0:
                    t_fid = float(lookup[fid]["scheduled_time"])
                    if t_fid < rb.last_actual_start + cross_sep - tol:
                        violations.append(
                            f"Boundary cross-rwy: {fid!r} on {other_rwy} "
                            f"t={t_fid} < boundary({rwy_key})"
                            f".last_actual_start({rb.last_actual_start})"
                            f" + cross({cross_sep})")

    # ── Fixed committed times ───────────────────────────────────────────
    if fixed_schedule is not None and len(fixed_schedule) > 0:
        for _, row in fixed_schedule.iterrows():
            fid = row["id"]
            if fid not in lookup:
                violations.append(
                    f"Fixed flight {fid!r} missing from schedule")
                continue
            expected = float(row["scheduled_time"])
            actual = float(lookup[fid]["scheduled_time"])
            if abs(actual - expected) > tol:
                violations.append(
                    f"Freeze integrity: {fid!r} scheduled_time changed "
                    f"from {expected} to {actual}")

    return violations
