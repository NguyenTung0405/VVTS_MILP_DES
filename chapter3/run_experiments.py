"""Chapter 3 v3 experiment driver.

Usage:
    python -m chapter3.run_experiments [--scenario vvts|synthetic_stress]
                                       [--reps 100] [--sigma 60] [--out DIR]

Scenarios:
  vvts (DEFAULT, main Chapter 4 instance): observed VVTS/FR24 traffic,
       2026-06-26 17:00-18:30 (08_VVTS_Data/.../vvts_app_input.csv).
  synthetic_stress: seeded Poisson instance (FL000...), reported only as
       a labelled synthetic stress test.

Runs, on the selected 50-flight instance (24 ARR + 26 DEP):
  1. zero-noise FCFS+R5 vs MILP+R5 (plans, verification, DES check)
  2. Monte Carlo with identical seeds for both policies
  3. with/without R5 comparison

Outputs (schedules, KPIs, CBC log) go to results_chapter3/ — never to
build/, dist/ or release/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chapter3.dataset import load_dataset, VVTS_SOURCE_PATH
from chapter3.params import Chapter3Params
from chapter3.experiments import (
    run_zero_noise, run_monte_carlo, run_r5_comparison,
    plan_kpis,
)

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "results_chapter3"


def _solver_summary(milp: dict) -> dict:
    info = milp["solver_info"]
    return {
        "status": milp["status"],
        "termination_reason": milp["termination_reason"],
        "objective": milp["objective"],
        "solve_time_s": milp["solve_time"],
        "n_variables": milp["n_variables"],
        "n_constraints": milp["n_constraints"],
        "pulp_status": info["pulp_status"],
        "solution_status": info["solution_status"],
        "cbc_result_line": info["cbc_result_line"],
        "cbc_lower_bound": info["cbc_lower_bound"],
        "mip_gap": info["mip_gap"],
        "time_limit_s": info["time_limit"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["vvts", "synthetic_stress"],
                    default="vvts",
                    help="vvts = main observed instance (default); "
                         "synthetic_stress = labelled synthetic stress test")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--sigma", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    out: Path = args.out or (DEFAULT_OUT / args.scenario)
    out.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.scenario)
    p = Chapter3Params()
    summary: dict = {"dataset": {
        "scenario": args.scenario,
        "role": ("main observed VVTS/FR24 instance" if args.scenario == "vvts"
                 else "synthetic stress test (NOT the main Chapter 4 result)"),
        "source": (str(VVTS_SOURCE_PATH) if args.scenario == "vvts"
                   else "seeded Poisson generator (chapter3/dataset.py)"),
        "n": len(df),
        "n_arr": int((df["operation"] == "ARR").sum()),
        "n_dep": int((df["operation"] == "DEP").sum()),
    }}

    # ── 1. Zero-noise ─────────────────────────────────────────────────────
    print("[1/3] Zero-noise FCFS+R5 vs MILP+R5 ...")
    zn = run_zero_noise(df, p)
    plans = zn["plans"]
    summary["zero_noise"] = {
        "fcfs": {
            "status": plans["fcfs"]["status"],
            "objective": plans["fcfs"]["objective"],
            "violations": plans["fcfs_violations"],
            "kpis": (plan_kpis(plans["fcfs"]["schedule"], p)
                     if plans["fcfs"]["schedule"] is not None else None),
        },
        "milp": {
            **_solver_summary(plans["milp"]),
            "violations": plans["milp_violations"],
            "kpis": (plan_kpis(plans["milp"]["schedule"], p)
                     if plans["milp"]["schedule"] is not None else None),
        },
        "des": {name: (blob["kpis"] if blob else None)
                for name, blob in zn["des"].items()},
    }
    schedules: dict[str, pd.DataFrame] = {}
    for name in ("fcfs", "milp"):
        sched = plans[name]["schedule"]
        if sched is not None:
            sched.to_csv(out / f"schedule_{name}_r5.csv", index=False)
            schedules[name] = sched
    log_text = plans["milp"]["solver_info"].get("log_text", "")
    if log_text:
        (out / "cbc_50flights.log").write_text(log_text, encoding="utf-8")

    # ── 2. Monte Carlo ────────────────────────────────────────────────────
    print(f"[2/3] Monte Carlo ({args.reps} reps, sigma={args.sigma}s, "
          f"same seeds for both policies) ...")
    mc = run_monte_carlo(df, schedules, p, n_reps=args.reps,
                         eta_sigma=args.sigma, base_seed=args.seed)
    summary["monte_carlo"] = {
        "n_reps": mc["n_reps"], "eta_sigma": mc["eta_sigma"],
        "base_seed": mc["base_seed"], "aggregate": mc["aggregate"],
        "paired_fcfs_minus_milp": mc.get("paired_fcfs_minus_milp"),
    }

    # ── 3. With / without R5 ──────────────────────────────────────────────
    print("[3/3] With vs without R5 ...")
    r5 = run_r5_comparison(df, p)
    summary["r5_comparison"] = {}
    for key in ("with_r5", "without_r5"):
        blob = r5[key]
        pk = blob["params"]
        summary["r5_comparison"][key] = {
            "fcfs_objective": blob["fcfs"]["objective"],
            "fcfs_status": blob["fcfs"]["status"],
            "fcfs_violations": blob["fcfs_violations"],
            "milp": _solver_summary(blob["milp"]),
            "milp_violations": blob["milp_violations"],
            "milp_kpis": (plan_kpis(blob["milp"]["schedule"], pk)
                          if blob["milp"]["schedule"] is not None else None),
        }
        if blob["milp"]["schedule"] is not None:
            blob["milp"]["schedule"].to_csv(
                out / f"schedule_milp_{key}.csv", index=False)
    if any(r5[k]["milp"]["status"] != "optimal" for k in ("with_r5", "without_r5")):
        summary["r5_comparison"]["_note"] = (
            "at least one solve is a timeout incumbent: the objective "
            "difference bounds the cost of R5 only loosely and must NOT be "
            "reported as the exact cost of R5")

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    print(f"Done. Results in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
