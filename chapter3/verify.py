"""Chapter 3 v3 independent schedule verifier (muc 3.7).

Pure pandas/python — no PuLP import. Checks a planned schedule (from FCFS
or MILP) against the model rules:

  - time windows E_i <= t_i <= L_i                     (R1)
  - delay consistency d_i >= t_i - T_i, d_i >= 0       (R2)
  - same-runway combined separation                     (R3)
  - cross-runway operational separation 60/45           (R4)
  - c_i = t_i + ROT_i + delta + q_i                     (R5a)
  - 0 <= q_i <= W_cross                                 (R5a bound)
  - every take-off vs crossing interval pair on 25L     (R5b)
  - every crossing vs crossing interval pair            (R5c)
  - crossing FIFO order matches landing order           (assumption 3.1)

Returns a list of violation strings; an empty list means the schedule is
valid.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chapter3.params import Chapter3Params, rot, same_rwy_sep

TOL = 0.51   # schedule times are rounded to 0.1 s; separations are integers


def _overlap(s1: float, e1: float, s2: float, e2: float, tol: float) -> bool:
    return s1 < e2 - tol and s2 < e1 - tol


def verify_schedule_ch3(schedule: pd.DataFrame,
                        df: pd.DataFrame,
                        params: Chapter3Params | None = None,
                        tol: float = TOL) -> list[str]:
    p = params or Chapter3Params()
    v: list[str] = []

    if schedule is None or len(schedule) == 0:
        return ["schedule is empty/None"]

    # ── Coverage ──────────────────────────────────────────────────────────
    in_ids = list(df["id"])
    out_ids = list(schedule["id"])
    if len(out_ids) != len(set(out_ids)):
        dup = sorted({i for i in out_ids if out_ids.count(i) > 1})
        v.append(f"duplicate ids in schedule: {dup}")
    missing = sorted(set(in_ids) - set(out_ids))
    if missing:
        v.append(f"ids missing from schedule: {missing}")
    extra = sorted(set(out_ids) - set(in_ids))
    if extra:
        v.append(f"unknown ids in schedule: {extra}")
    if v:
        return v

    E = dict(zip(df["id"], df["earliest"].astype(float)))
    T = dict(zip(df["id"], df["target"].astype(float)))
    L = dict(zip(df["id"], df["latest"].astype(float)))
    recat = dict(zip(df["id"], df["recat"]))
    op = dict(zip(df["id"], df["operation"]))

    t = dict(zip(schedule["id"], schedule["scheduled_time"].astype(float)))
    d = dict(zip(schedule["id"], schedule["delay"].astype(float)))

    # When R5 is enabled, the crossing columns are REQUIRED — a schedule
    # that silently drops them is invalid, not exempt from R5 checks.
    c: dict[str, float] = {}
    q: dict[str, float] = {}
    has_xing = p.enable_crossing
    if p.enable_crossing:
        missing_cols = [col for col in ("crossing_time", "crossing_wait")
                        if col not in schedule.columns]
        if missing_cols:
            v.append(f"R5a: schedule is missing required column(s) "
                     f"{missing_cols} while R5 is enabled")
            has_xing = False
        else:
            for _, r in schedule.iterrows():
                if op[r["id"]] == "ARR":
                    cv = float(r["crossing_time"])
                    qv = float(r["crossing_wait"])
                    if math.isnan(cv) or math.isnan(qv):
                        v.append(f"R5a: {r['id']} (ARR) missing crossing_time/"
                                 f"crossing_wait while R5 is enabled")
                        continue
                    c[r["id"]] = cv
                    q[r["id"]] = qv

    arr_ids = [i for i in in_ids if op[i] == "ARR"]
    dep_ids = [i for i in in_ids if op[i] == "DEP"]

    # ── R1 / R2 ───────────────────────────────────────────────────────────
    # The reported delay must EQUAL max(0, t_i - T_i): the MILP constraint
    # is only d_i >= t_i - T_i, but a reported value above the true delay
    # would inflate every KPI, so the verifier pins it exactly.
    for i in in_ids:
        if t[i] < E[i] - tol or t[i] > L[i] + tol:
            v.append(f"R1: {i} t={t[i]:.1f} outside [{E[i]:.0f}, {L[i]:.0f}]")
        true_delay = max(0.0, t[i] - T[i])
        if abs(d[i] - true_delay) > tol:
            v.append(f"R2: {i} reported d={d[i]:.1f} != "
                     f"max(0, t - T) = {true_delay:.1f}")

    # ── R3: all same-runway pairs, leader by time ─────────────────────────
    for group in (arr_ids, dep_ids):
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                i, j = group[a], group[b]
                lead, foll = (i, j) if t[i] <= t[j] else (j, i)
                req = same_rwy_sep(recat[lead], recat[foll])
                gap = t[foll] - t[lead]
                if gap < req - tol:
                    v.append(f"R3: {lead}->{foll} gap={gap:.1f}s < {req:.0f}s")

    # ── R4: every (ARR, DEP) pair ─────────────────────────────────────────
    for i in arr_ids:
        for j in dep_ids:
            if t[i] <= t[j]:
                req, gap, tag = p.sep_ad, t[j] - t[i], f"{i}(ARR)->{j}(DEP)"
            else:
                req, gap, tag = p.sep_da, t[i] - t[j], f"{j}(DEP)->{i}(ARR)"
            if gap < req - tol:
                v.append(f"R4: {tag} gap={gap:.1f}s < {req:.0f}s")

    if has_xing:
        # ── R5a: definition + wait bound ──────────────────────────────────
        for i in arr_ids:
            if i not in c:
                continue
            expect = t[i] + rot(recat[i]) + p.delta + q[i]
            if abs(c[i] - expect) > tol:
                v.append(f"R5a: {i} c={c[i]:.1f} != t+ROT+delta+q={expect:.1f}")
            if q[i] < -tol:
                v.append(f"R5a: {i} q={q[i]:.1f} < 0")
            if q[i] > p.w_cross + tol:
                v.append(f"R5a: {i} q={q[i]:.1f} > W_cross={p.w_cross:.0f}")

        # ── R5b/R5c: all occupancy interval pairs on 25L ──────────────────
        intervals = [(t[j], t[j] + rot(recat[j]), f"{j}:TKOF") for j in dep_ids]
        intervals += [(c[i], c[i] + p.tau_cross, f"{i}:CROSS")
                      for i in arr_ids if i in c]
        for a in range(len(intervals)):
            for b in range(a + 1, len(intervals)):
                s1, e1, id1 = intervals[a]
                s2, e2, id2 = intervals[b]
                if _overlap(s1, e1, s2, e2, tol):
                    v.append(f"R5b/R5c: 25L overlap {id1} [{s1:.1f},{e1:.1f}] "
                             f"vs {id2} [{s2:.1f},{e2:.1f}]")

        # ── FIFO assumption: crossing order == landing order ──────────────
        by_landing = sorted((i for i in arr_ids if i in c), key=lambda i: t[i])
        by_crossing = sorted(by_landing, key=lambda i: c[i])
        if by_landing != by_crossing:
            v.append(f"FIFO: crossing order {by_crossing} != "
                     f"landing order {by_landing}")

    return v
