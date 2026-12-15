"""
Monte Carlo orchestrator — runs DES for all policies and collects results.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from models.des_simulator import run_monte_carlo
from models.policies import get_schedule


def run_all_policies(
    df,
    policies: list[str] = None,
    n_reps: int = cfg.DEFAULT_MC_REPS,
    noise_std: float = cfg.DEFAULT_NOISE_STD,
    base_seed: int = 0,
    cps_k: int = cfg.DEFAULT_CPS_K,
    progress_cb=None,
):
    """
    Run Monte Carlo for each policy.
    Returns dict: {policy_name: mc_result_dict, ...}
    Also returns deterministic schedules: {policy_name: solver_result, ...}
    """
    if policies is None:
        policies = ["FCFS", "CPS", "MILP"]

    schedules = {}
    mc_results = {}
    total_runs = len(policies) * n_reps
    completed = 0

    for policy in policies:
        sched = get_schedule(df, policy, k=cps_k)
        if sched is None:
            continue
        schedules[policy] = sched

        def _progress(rep, n, _policy=policy):
            nonlocal completed
            completed = sum(
                n_reps for p in policies if p in mc_results
            ) + rep
            if progress_cb:
                progress_cb(completed, total_runs, _policy)

        mc = run_monte_carlo(
            df,
            sched["schedule"],
            n_reps=n_reps,
            noise_std=noise_std,
            base_seed=base_seed,
            progress_cb=_progress,
        )
        mc_results[policy] = mc

    return {"schedules": schedules, "mc_results": mc_results}


def run_sensitivity(
    df,
    noise_levels: list[int] = None,
    n_reps: int = 50,
    policies: list[str] = None,
    cps_k: int = cfg.DEFAULT_CPS_K,
    progress_cb=None,
):
    """Sweep noise σ levels, return results per (noise, policy)."""
    if noise_levels is None:
        noise_levels = cfg.DEFAULT_NOISE_LEVELS
    if policies is None:
        policies = ["FCFS", "CPS", "MILP"]

    schedules = {}
    for policy in policies:
        sched = get_schedule(df, policy, k=cps_k)
        if sched:
            schedules[policy] = sched

    results = {}
    total = len(noise_levels) * len(schedules) * n_reps
    done = 0

    for noise_std in sorted(noise_levels):
        results[noise_std] = {}
        for policy, sched in schedules.items():
            def _progress(rep, n, _ns=noise_std, _p=policy):
                nonlocal done
                done += 1
                if progress_cb:
                    progress_cb(done, total, f"σ={_ns} {_p}")

            mc = run_monte_carlo(
                df,
                sched["schedule"],
                n_reps=n_reps,
                noise_std=noise_std,
                base_seed=0,
                progress_cb=_progress,
            )
            results[noise_std][policy] = mc

    return {"schedules": schedules, "sensitivity": results}
