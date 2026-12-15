"""Chapter 3 v3 FCFS baseline (muc 3.5.1) with crossing-slot placement.

Same data, same occupancy durations, same W_cross and same no-overlap
rule on 25L as the MILP:
  1. Sort all flights by target T_i ascending (tie-break: id).
  2. Assign each flight the earliest time satisfying R1, R3, R4 given all
     previously assigned flights; a DEP additionally may not overlap any
     already-placed crossing interval on 25L.
  3. For each ARR, place its crossing in the earliest free slot on 25L
     from t_i + ROT_i + delta, avoiding placed take-offs and placed
     crossings (greedy, FIFO order preserved).
  4. If the earliest slot gives q_i > W_cross, FCFS reports the scenario
     infeasible — W_cross is never relaxed and violating schedules are
     never returned.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chapter3.params import Chapter3Params, rot, same_rwy_sep


def _earliest_clear_of_intervals(start: float, duration: float,
                                 busy: list[tuple[float, float]]) -> float:
    """Earliest time >= start whose [t, t+duration] overlaps no busy interval."""
    t = start
    for (b0, b1) in sorted(busy):
        if t + duration <= b0 + 1e-9:
            break
        if t < b1 - 1e-9:          # [t, t+dur] overlaps [b0, b1] -> push past it
            t = b1
    return t


def solve_fcfs_ch3(df: pd.DataFrame,
                   params: Chapter3Params | None = None) -> dict:
    """Greedy FCFS schedule under Chapter 3 v3 rules.

    Returns dict with keys: status ('fcfs_ok' | 'fcfs_infeasible'),
    schedule (DataFrame | None), objective, solve_time, infeasible_reason.
    The objective uses the same formula (3.1) as the MILP.
    """
    p = params or Chapter3Params()
    import time as _time
    t0 = _time.perf_counter()

    order = df.sort_values(["target", "id"]).to_dict("records")

    assigned: list[dict] = []          # all placed flights (runway events)
    crossings: list[dict] = []         # placed crossing slots (ARR, FIFO)
    dep_intervals: list[tuple[float, float]] = []   # [t_j, t_j+ROT_j] on 25L
    xing_intervals: list[tuple[float, float]] = []  # [c_i, c_i+tau] on 25L

    def fail(reason: str) -> dict:
        return {
            "status": "fcfs_infeasible",
            "schedule": None,
            "objective": None,
            "solve_time": round(_time.perf_counter() - t0, 3),
            "infeasible_reason": reason,
        }

    for ac in order:
        fid, cat, oper = str(ac["id"]), str(ac["recat"]), str(ac["operation"])
        t = float(ac["earliest"])                       # R1 lower bound (E=T)

        # R3: separation from every earlier flight on the same runway.
        for prev in assigned:
            if prev["runway"] == ac["runway"]:
                t = max(t, prev["t"] + same_rwy_sep(prev["recat"], cat))
        # R4: earlier flights of the other flow (FCFS keeps target order).
        for prev in assigned:
            if prev["operation"] != oper:
                sep = p.sep_ad if prev["operation"] == "ARR" else p.sep_da
                t = max(t, prev["t"] + sep)

        if oper == "DEP" and p.enable_crossing:
            # Take-off occupancy may not overlap already-placed crossings.
            t = _earliest_clear_of_intervals(t, rot(cat), xing_intervals)

        if t > float(ac["latest"]) + 1e-9:
            return fail(f"{fid}: earliest feasible runway time {t:.1f}s "
                        f"exceeds latest {ac['latest']}s (R1)")

        entry = {
            "id": fid, "recat": cat, "operation": oper,
            "runway": str(ac["runway"]), "target": float(ac["target"]),
            "t": t, "rot": rot(cat),
        }
        assigned.append(entry)
        if oper == "DEP":
            dep_intervals.append((t, t + rot(cat)))

        if oper == "ARR" and p.enable_crossing:
            # Step 3: earliest crossing slot from the stop bar, FIFO.
            ready = t + rot(cat) + p.delta
            c_lb = ready
            if crossings:
                c_lb = max(c_lb, crossings[-1]["c"] + p.tau_cross)  # FIFO
            c_i = _earliest_clear_of_intervals(
                c_lb, p.tau_cross, dep_intervals + xing_intervals)
            q_i = c_i - ready
            if q_i > p.w_cross + 1e-9:
                return fail(f"{fid}: crossing wait q={q_i:.1f}s exceeds "
                            f"W_cross={p.w_cross}s")
            crossings.append({"id": fid, "c": c_i, "q": q_i})
            xing_intervals.append((c_i, c_i + p.tau_cross))
            entry["c"] = c_i
            entry["q"] = q_i

    rows = []
    for e in assigned:
        row = {
            "id": e["id"], "recat": e["recat"], "operation": e["operation"],
            "runway": e["runway"], "target": e["target"],
            "scheduled_time": round(e["t"], 1),
            "delay": round(max(0.0, e["t"] - e["target"]), 1),
            "rot": e["rot"],
            "runway_interval_start": round(e["t"], 1),
            "runway_interval_end": round(e["t"] + e["rot"], 1),
            "crossing_time": np.nan, "crossing_wait": np.nan,
            "crossing_interval_start": np.nan, "crossing_interval_end": np.nan,
        }
        if "c" in e:
            row.update({
                "crossing_time": round(e["c"], 1),
                "crossing_wait": round(e["q"], 1),
                "crossing_interval_start": round(e["c"], 1),
                "crossing_interval_end": round(e["c"] + p.tau_cross, 1),
            })
        rows.append(row)

    sched = pd.DataFrame(rows).sort_values("scheduled_time").reset_index(drop=True)
    weight = dict(zip(df["id"], df.get("weight", pd.Series(1.0, index=df.index)).astype(float)))
    objective = sum(weight[r["id"]] * r["delay"] for _, r in sched.iterrows())
    if p.enable_crossing:
        objective += p.lam * sum(
            weight[r["id"]] * r["crossing_wait"]
            for _, r in sched.iterrows() if r["operation"] == "ARR")

    return {
        "status": "fcfs_ok",
        "schedule": sched,
        "objective": round(float(objective), 1),
        "solve_time": round(_time.perf_counter() - t0, 3),
        "infeasible_reason": None,
    }
