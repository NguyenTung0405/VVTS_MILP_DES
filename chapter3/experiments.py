"""Chapter 3 v3 experiment flows (muc 3.3, 3.6.3, va yeu cau muc 10).

Supported experiments:
  - FCFS + R5 vs MILP + R5 (zero-noise plan + DES check)
  - Monte Carlo under identical noise seeds for both policies
  - with/without R5 comparison

This module never imports the legacy rolling-horizon / CPS / closed-loop
code; FCFS and MILP always run on the same data and the same noise maps.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chapter3.params import Chapter3Params
from chapter3.milp import solve_milp_ch3, SolveStatus
from chapter3.fcfs import solve_fcfs_ch3
from chapter3.verify import verify_schedule_ch3
from chapter3.des import run_des_ch3, make_noise_maps, DesResult


# ── KPI helpers ───────────────────────────────────────────────────────────

def _ci95_halfwidth(a: np.ndarray) -> float:
    """Half-width of the normal-approximation 95% CI of the mean."""
    a = np.asarray(a, dtype=float)
    if len(a) < 2:
        return 0.0
    return round(float(1.96 * a.std(ddof=1) / np.sqrt(len(a))), 2)


def _stats(values: list[float]) -> dict:
    if not values:
        return {"total": 0.0, "mean": 0.0, "max": 0.0, "p95": 0.0}
    a = np.asarray(values, dtype=float)
    return {
        "total": round(float(a.sum()), 1),
        "mean": round(float(a.mean()), 2),
        "max": round(float(a.max()), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
    }


def plan_kpis(schedule: pd.DataFrame, params: Chapter3Params) -> dict:
    delays = schedule["delay"].astype(float).tolist()
    out = {"delay": _stats(delays)}
    if params.enable_crossing and "crossing_wait" in schedule.columns:
        qs = schedule.loc[schedule["operation"] == "ARR",
                          "crossing_wait"].astype(float).dropna().tolist()
        out["crossing_wait"] = _stats(qs)
        out["n_exceed_w_cross"] = int(sum(1 for x in qs
                                          if x > params.w_cross + 0.51))
    return out


def des_kpis(res: DesResult, params: Chapter3Params) -> dict:
    frame = res.to_frame()
    delays = frame["execution_delay"].dropna().astype(float).tolist()
    out = {"delay": _stats(delays)}
    if params.enable_crossing:
        qs = frame.loc[frame["operation"] == "ARR",
                       "crossing_wait_actual"].dropna().astype(float).tolist()
        out["crossing_wait"] = _stats(qs)
        out["n_exceed_w_cross"] = int(sum(1 for x in qs
                                          if x > params.w_cross + 0.51))
    out["n_rot_exceeds_60"] = int(frame["rot_exceeds_60"].sum())
    out["n_25L_overlaps"] = len(res.overlap_violations_25L())
    return out


# ── Planning (one dataset, both policies) ─────────────────────────────────

def plan_both(df: pd.DataFrame, params: Chapter3Params) -> dict:
    """Solve FCFS and MILP on the same data; verify both independently."""
    fcfs = solve_fcfs_ch3(df, params)
    milp = solve_milp_ch3(df, params)

    out = {"params": params, "fcfs": fcfs, "milp": milp}
    out["fcfs_violations"] = (
        verify_schedule_ch3(fcfs["schedule"], df, params)
        if fcfs["schedule"] is not None else None)
    out["milp_violations"] = (
        verify_schedule_ch3(milp["schedule"], df, params)
        if milp["schedule"] is not None else None)
    return out


# ── Experiment 1: zero-noise ──────────────────────────────────────────────

def run_zero_noise(df: pd.DataFrame,
                   params: Chapter3Params | None = None) -> dict:
    p = params or Chapter3Params()
    plans = plan_both(df, p)
    out = {"plans": plans, "des": {}}
    for name in ("fcfs", "milp"):
        sched = plans[name]["schedule"]
        if sched is None:
            out["des"][name] = None
            continue
        res = run_des_ch3(sched, p)          # no noise
        out["des"][name] = {
            "kpis": des_kpis(res, p),
            "result": res,
        }
    return out


# ── Experiment 2: Monte Carlo, identical seeds for both policies ─────────

def run_monte_carlo(df: pd.DataFrame,
                    schedules: dict[str, pd.DataFrame],
                    params: Chapter3Params | None = None,
                    n_reps: int = 100,
                    eta_sigma: float = 60.0,
                    base_seed: int = 12345) -> dict:
    """Run n_reps DES replications; rep k uses seed base_seed + k and the
    SAME noise maps for every schedule in `schedules`."""
    p = params or Chapter3Params()
    per_policy: dict[str, list[dict]] = {k: [] for k in schedules}
    for rep in range(n_reps):
        seed = base_seed + rep
        eta, rd = make_noise_maps(df, seed, eta_sigma=eta_sigma)
        for name, sched in schedules.items():
            res = run_des_ch3(sched, p, eta_noise=eta, rot_delta=rd)
            per_policy[name].append(des_kpis(res, p))

    def _agg(kpi_list: list[dict]) -> dict:
        def series(path):
            vals = []
            for k in kpi_list:
                node = k
                for key in path:
                    node = node[key]
                vals.append(node)
            return np.asarray(vals, dtype=float)

        agg = {}
        for metric in ("total", "mean", "max", "p95"):
            s = series(("delay", metric))
            agg[f"delay_{metric}_mean"] = round(float(s.mean()), 2)
            agg[f"delay_{metric}_std"] = round(float(s.std(ddof=1)), 2) if len(s) > 1 else 0.0
            agg[f"delay_{metric}_ci95"] = _ci95_halfwidth(s)
        if p.enable_crossing:
            for metric in ("mean", "max"):
                s = series(("crossing_wait", metric))
                agg[f"crossing_wait_{metric}_mean"] = round(float(s.mean()), 2)
                agg[f"crossing_wait_{metric}_ci95"] = _ci95_halfwidth(s)
            agg["exceed_w_cross_total"] = int(series(("n_exceed_w_cross",)).sum())
        agg["rot_exceeds_60_total"] = int(series(("n_rot_exceeds_60",)).sum())
        agg["overlaps_25L_total"] = int(series(("n_25L_overlaps",)).sum())
        return agg

    out = {
        "n_reps": n_reps,
        "eta_sigma": eta_sigma,
        "base_seed": base_seed,
        "per_rep": per_policy,
        "aggregate": {name: _agg(lst) for name, lst in per_policy.items()},
    }

    # Paired FCFS-MILP differences: rep k uses the SAME noise maps for both
    # policies, so per-rep differences are the statistically correct
    # comparison (paired design), reported with a 95% CI.
    if "fcfs" in per_policy and "milp" in per_policy:
        paired = {}
        for metric in ("total", "mean", "max", "p95"):
            f = np.array([k["delay"][metric] for k in per_policy["fcfs"]])
            m = np.array([k["delay"][metric] for k in per_policy["milp"]])
            diff = f - m
            paired[f"delay_{metric}"] = {
                "fcfs_mean": round(float(f.mean()), 2),
                "milp_mean": round(float(m.mean()), 2),
                "diff_mean": round(float(diff.mean()), 2),
                "diff_std": round(float(diff.std(ddof=1)), 2) if len(diff) > 1 else 0.0,
                "diff_ci95": _ci95_halfwidth(diff),
                "reduction_pct": (round(float(diff.mean() / f.mean() * 100), 1)
                                  if f.mean() > 0 else None),
                "milp_better_in_reps": int((diff > 0).sum()),
            }
        out["paired_fcfs_minus_milp"] = paired
    return out


# ── Experiment 3: with vs without R5 ──────────────────────────────────────

def run_r5_comparison(df: pd.DataFrame,
                      base: Chapter3Params | None = None) -> dict:
    p_on = base or Chapter3Params()
    p_off = dataclasses.replace(p_on, enable_crossing=False)
    return {
        "with_r5": plan_both(df, p_on),
        "without_r5": plan_both(df, p_off),
    }
