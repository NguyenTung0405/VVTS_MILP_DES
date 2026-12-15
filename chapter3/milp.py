"""Chapter 3 v3 MILP (muc 3.4) — one-shot scheduling with crossing extension.

Variables
  t_i  (all flights)          runway-use time            (R1 as variable bounds)
  d_i  (all flights)          delay vs target
  c_i  (ARR only)             25L crossing entry time
  q_i  (ARR only)             stop-bar wait, bounded [0, W_cross]
  y_ij (same-runway pairs)    order on same runway       (601 for 24+26)
  z_ij (ARR x DEP)            R4 cross-runway order      (624)
  x_ij (ARR x DEP)            R5b crossing-vs-takeoff order (624)

Objective (3.1):  min sum(w_i d_i) + lambda * sum_{i in A}(w_i q_i)

Constraint names follow Bang 3.3:
  delay_def_i | wake_fwd_i_j / wake_bwd_i_j | cross_fwd_i_j / cross_bwd_i_j |
  xing_def_i | xing_dep_fwd_i_j / xing_dep_bwd_i_j |
  xing_seq_fwd_i_k / xing_seq_bwd_i_k

Big-M is computed per pair and per direction (muc 3.4.6) via
chapter3.params.big_m — no global huge constant.

Deliberately NOT supported (Chapter 3 v3 scope lock): rolling horizon,
boundary state, fixed_schedule/fixed_time, cps_limit.
"""

from __future__ import annotations

import os
import re
import sys
import time
import tempfile
from enum import Enum
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.platform == "win32":
    # CBC command strings are split on whitespace inside PuLP; keep temp
    # files away from the user profile (account name contains a space).
    _tmp = Path("C:/tmp/pulp_cbc")
    _tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(_tmp)
    os.environ["TEMP"] = str(_tmp)
else:
    _tmp = Path(tempfile.gettempdir())

import pulp

from chapter3.params import (
    Chapter3Params, FlightWindows, big_m, rot, same_rwy_sep,
)
from models.runtime_resources import resolve_cbc_path


class SolveStatus(Enum):
    OPTIMAL = "optimal"
    FEASIBLE_TIMEOUT = "feasible_timeout"
    INFEASIBLE = "infeasible"
    NO_SOLUTION = "no_solution"


MIP_GAP_UNAVAILABLE = "khong kha dung"


def _windows(df: pd.DataFrame) -> dict[str, FlightWindows]:
    return {
        r["id"]: FlightWindows(E=float(r["earliest"]), L=float(r["latest"]),
                               rot=rot(r["recat"]))
        for _, r in df.iterrows()
    }


def _parse_cbc_log(log_text: str) -> dict:
    """Extract termination info actually reported by CBC.

    Returns dict with keys: result_line, objective, lower_bound, gap.
    gap is None when CBC did not report one; for a proven-optimal result
    the gap is 0 by definition (CBC prints 'Optimal solution found').
    """
    info: dict = {"result_line": None, "objective": None,
                  "lower_bound": None, "gap": None}
    if not log_text:
        return info
    m = re.search(r"^Result\s*-\s*(.+)$", log_text, re.MULTILINE)
    if m:
        info["result_line"] = m.group(1).strip()
    m = re.search(r"^Objective value:\s*([-\d.eE+]+)", log_text, re.MULTILINE)
    if m:
        info["objective"] = float(m.group(1))
    m = re.search(r"^Lower bound:\s*([-\d.eE+]+)", log_text, re.MULTILINE)
    if m:
        info["lower_bound"] = float(m.group(1))
    m = re.search(r"^Gap:\s*([-\d.eE+]+)", log_text, re.MULTILINE)
    if m:
        info["gap"] = float(m.group(1))
    elif info["result_line"] and "Optimal solution found" in info["result_line"]:
        info["gap"] = 0.0
    elif info["objective"] is not None and info["lower_bound"] is not None:
        denom = max(abs(info["objective"]), 1e-9)
        info["gap"] = abs(info["objective"] - info["lower_bound"]) / denom
    return info


def _classify(pulp_status: int, sol_status: int | None) -> SolveStatus:
    """CBC reports a time-limit incumbent as PuLP Optimal + IntegerFeasible;
    treat that as feasible-timeout, never as proven optimal."""
    if pulp_status == pulp.LpStatusOptimal:
        if sol_status == getattr(pulp, "LpSolutionIntegerFeasible", 2):
            return SolveStatus.FEASIBLE_TIMEOUT
        return SolveStatus.OPTIMAL
    if pulp_status == pulp.LpStatusInfeasible:
        return SolveStatus.INFEASIBLE
    return SolveStatus.NO_SOLUTION


def _make_solver(time_limit: int, log_path: Path):
    cbc = resolve_cbc_path()
    kwargs = dict(msg=0, timeLimit=time_limit, logPath=str(log_path))
    if cbc.source == "bundled":
        if not cbc.ok:
            raise FileNotFoundError(cbc.error or "Bundled CBC not found")
        return pulp.COIN_CMD(path=str(cbc.path), **kwargs)
    return pulp.PULP_CBC_CMD(**kwargs)


def solve_milp_ch3(
    df: pd.DataFrame,
    params: Chapter3Params | None = None,
    fix_x: dict[tuple[str, str], int] | None = None,
    fix_y: dict[tuple[str, str], int] | None = None,
) -> dict:
    """Solve the Chapter 3 v3 MILP.

    fix_x / fix_y: optional {(i, j): 0 or 1} to pin ordering binaries —
    used only by the unit tests (Test 1 forces x=0 and x=1).

    Always returns a dict:
      status            SolveStatus.value
      schedule          DataFrame (None when no incumbent)
      objective         float | None
      solve_time        seconds
      n_variables, n_constraints
      solver_info       dict (pulp/CBC statuses, log path, mip_gap, ...)
    mip_gap is the value actually read from the CBC log, or
    'khong kha dung' when CBC did not report one.
    """
    p = params or Chapter3Params()
    fix_x = fix_x or {}
    fix_y = fix_y or {}

    ids = list(df["id"])
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate flight ids in input")
    recat = dict(zip(df["id"], df["recat"]))
    op = dict(zip(df["id"], df["operation"]))
    rwy = dict(zip(df["id"], df["runway"]))
    E = dict(zip(df["id"], df["earliest"].astype(float)))
    T = dict(zip(df["id"], df["target"].astype(float)))
    L = dict(zip(df["id"], df["latest"].astype(float)))
    w = dict(zip(df["id"], df.get("weight", pd.Series(1.0, index=df.index)).astype(float)))
    fw = _windows(df)

    arr_ids = [i for i in ids if op[i] == "ARR"]
    dep_ids = [j for j in ids if op[j] == "DEP"]

    # Pair sets (muc 3.4.1). Psame keeps df order for i<j.
    p_same = [(ids[a], ids[b]) for a in range(len(ids))
              for b in range(a + 1, len(ids)) if rwy[ids[a]] == rwy[ids[b]]]
    p_cross = [(i, j) for i in arr_ids for j in dep_ids]
    p_arr = [(i, k) for (i, k) in p_same if op[i] == "ARR" and op[k] == "ARR"]

    prob = pulp.LpProblem("Chapter3_VVTS_Crossing", pulp.LpMinimize)

    # ── Variables ─────────────────────────────────────────────────────────
    # R1 (3.2) enters as variable bounds of t_i.
    t = {i: pulp.LpVariable(f"t_{i}", lowBound=E[i], upBound=L[i]) for i in ids}
    d = {i: pulp.LpVariable(f"d_{i}", lowBound=0) for i in ids}
    y = {(i, j): pulp.LpVariable(f"y_{i}_{j}", cat="Binary") for (i, j) in p_same}

    c = {}
    q = {}
    z = {}
    x = {}
    if p.enable_crossing:
        c = {i: pulp.LpVariable(f"c_{i}", lowBound=0) for i in arr_ids}
        q = {i: pulp.LpVariable(f"q_{i}", lowBound=0, upBound=p.w_cross)
             for i in arr_ids}
        x = {(i, j): pulp.LpVariable(f"x_{i}_{j}", cat="Binary")
             for (i, j) in p_cross}
    z = {(i, j): pulp.LpVariable(f"z_{i}_{j}", cat="Binary")
         for (i, j) in p_cross}

    # ── Objective (3.1) ───────────────────────────────────────────────────
    obj = pulp.lpSum(w[i] * d[i] for i in ids)
    if p.enable_crossing:
        obj = obj + p.lam * pulp.lpSum(w[i] * q[i] for i in arr_ids)
    prob += obj

    # ── R2 (3.3): delay definition ────────────────────────────────────────
    for i in ids:
        prob += d[i] >= t[i] - T[i], f"delay_def_{i}"

    # ── R3 (3.4)-(3.5): same-runway combined separation ───────────────────
    for (i, j) in p_same:
        d_ij = same_rwy_sep(recat[i], recat[j])
        d_ji = same_rwy_sep(recat[j], recat[i])
        m_ij = big_m(fw[i], fw[j], "R3_fwd", p, delta_ij=d_ij)
        m_ji = big_m(fw[j], fw[i], "R3_fwd", p, delta_ij=d_ji)
        prob += t[j] >= t[i] + d_ij - m_ij * (1 - y[(i, j)]), f"wake_fwd_{i}_{j}"
        prob += t[i] >= t[j] + d_ji - m_ji * y[(i, j)], f"wake_bwd_{i}_{j}"

    # ── R4 (3.6)-(3.7): cross-runway operational separation ───────────────
    for (i, j) in p_cross:
        m_ij = big_m(fw[i], fw[j], "R4_fwd", p)
        m_ji = big_m(fw[i], fw[j], "R4_bwd", p)
        prob += t[j] >= t[i] + p.sep_ad - m_ij * (1 - z[(i, j)]), f"cross_fwd_{i}_{j}"
        prob += t[i] >= t[j] + p.sep_da - m_ji * z[(i, j)], f"cross_bwd_{i}_{j}"

    if p.enable_crossing:
        # ── R5a (3.8): crossing time definition ───────────────────────────
        for i in arr_ids:
            prob += c[i] == t[i] + rot(recat[i]) + p.delta + q[i], f"xing_def_{i}"

        # ── R5b (3.9)-(3.10): crossing vs take-off on 25L ────────────────
        for (i, j) in p_cross:
            m1 = big_m(fw[i], fw[j], "R5b_1", p)
            m2 = big_m(fw[i], fw[j], "R5b_2", p)
            prob += t[j] >= c[i] + p.tau_cross - m1 * (1 - x[(i, j)]), \
                f"xing_dep_fwd_{i}_{j}"
            prob += c[i] >= t[j] + rot(recat[j]) - m2 * x[(i, j)], \
                f"xing_dep_bwd_{i}_{j}"

        # ── R5c (3.11)-(3.12): crossing vs crossing, reuse y (FIFO) ──────
        for (i, k) in p_arr:
            m1 = big_m(fw[i], fw[k], "R5c_1", p)
            m2 = big_m(fw[i], fw[k], "R5c_2", p)
            prob += c[k] >= c[i] + p.tau_cross - m1 * (1 - y[(i, k)]), \
                f"xing_seq_fwd_{i}_{k}"
            prob += c[i] >= c[k] + p.tau_cross - m2 * y[(i, k)], \
                f"xing_seq_bwd_{i}_{k}"

    # ── Test-only pinned orderings ────────────────────────────────────────
    for (i, j), val in fix_x.items():
        if (i, j) not in x:
            raise KeyError(f"fix_x pair {(i, j)} is not an (ARR, DEP) pair")
        prob += x[(i, j)] == int(val), f"fix_x_{i}_{j}"
    for (i, j), val in fix_y.items():
        key = (i, j) if (i, j) in y else (j, i)
        if key not in y:
            raise KeyError(f"fix_y pair {(i, j)} is not a same-runway pair")
        v = int(val) if key == (i, j) else 1 - int(val)
        prob += y[key] == v, f"fix_y_{key[0]}_{key[1]}"

    # ── Solve ─────────────────────────────────────────────────────────────
    log_dir = Path(tempfile.mkdtemp(prefix="ch3_cbc_", dir=str(_tmp)))
    log_path = log_dir / "cbc.log"
    solver = _make_solver(p.time_limit, log_path)

    t0 = time.perf_counter()
    prob.solve(solver)
    solve_time = time.perf_counter() - t0

    log_text = ""
    try:
        log_text = log_path.read_text(errors="replace")
    except OSError:
        pass
    cbc_info = _parse_cbc_log(log_text)

    status = _classify(prob.status, getattr(prob, "sol_status", None))
    # Trust the CBC result line over the PuLP mapping when they disagree.
    if (status == SolveStatus.OPTIMAL and cbc_info["result_line"]
            and "Optimal solution found" not in cbc_info["result_line"]):
        status = SolveStatus.FEASIBLE_TIMEOUT

    mip_gap = cbc_info["gap"] if cbc_info["gap"] is not None else MIP_GAP_UNAVAILABLE

    solver_info = {
        "pulp_status": pulp.LpStatus.get(prob.status, "Unknown"),
        "solution_status": pulp.LpSolution.get(
            getattr(prob, "sol_status", None), "Unknown"),
        "cbc_result_line": cbc_info["result_line"],
        "cbc_objective": cbc_info["objective"],
        "cbc_lower_bound": cbc_info["lower_bound"],
        "mip_gap": mip_gap,
        "time_limit": p.time_limit,
        "log_path": str(log_path),
        "log_text": log_text,
    }

    base = {
        "status": status.value,
        "termination_reason": (cbc_info["result_line"] or status.value),
        "solve_time": round(solve_time, 3),
        "n_variables": prob.numVariables(),
        "n_constraints": prob.numConstraints(),
        "solver_info": solver_info,
        "params": p,
    }

    if status in (SolveStatus.INFEASIBLE, SolveStatus.NO_SOLUTION):
        return {**base, "schedule": None, "objective": None}

    # ── Extract schedule ──────────────────────────────────────────────────
    rows = []
    for i in ids:
        ti = float(pulp.value(t[i]))
        di = max(0.0, float(pulp.value(d[i])))
        row = {
            "id": i,
            "recat": recat[i],
            "operation": op[i],
            "runway": rwy[i],
            "target": T[i],
            "scheduled_time": round(ti, 1),
            "delay": round(di, 1),
            "rot": rot(recat[i]),
            "runway_interval_start": round(ti, 1),
            "runway_interval_end": round(ti + rot(recat[i]), 1),
            "crossing_time": np.nan,
            "crossing_wait": np.nan,
            "crossing_interval_start": np.nan,
            "crossing_interval_end": np.nan,
        }
        if p.enable_crossing and op[i] == "ARR":
            ci = float(pulp.value(c[i]))
            qi = float(pulp.value(q[i]))
            row.update({
                "crossing_time": round(ci, 1),
                "crossing_wait": round(qi, 1),
                "crossing_interval_start": round(ci, 1),
                "crossing_interval_end": round(ci + p.tau_cross, 1),
            })
        rows.append(row)

    sched = pd.DataFrame(rows).sort_values("scheduled_time").reset_index(drop=True)
    return {
        **base,
        "schedule": sched,
        "objective": round(float(pulp.value(prob.objective)), 1),
    }
