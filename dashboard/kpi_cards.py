"""
KPI metric cards and summary components for Streamlit.
"""

from __future__ import annotations
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from analysis.statistics import compute_improvement, compute_fuel_savings


def show_deterministic_kpis(schedules: dict):
    """Display KPI cards for deterministic solver results."""
    policies = list(schedules.keys())
    cols = st.columns(len(policies))

    baseline_delay = schedules.get("FCFS", {}).get("objective", 0)

    for col, policy in zip(cols, policies):
        res = schedules[policy]
        sched = res["schedule"]
        total = res["objective"]
        mean = round(sched["delay"].mean(), 1)
        p95 = round(sched["delay"].quantile(0.95), 1)
        mx = round(sched["delay"].max(), 1)

        imp = compute_improvement(baseline_delay, total) if policy != "FCFS" else 0

        with col:
            st.metric(f"{policy} — Total Delay", f"{total:.0f}s",
                      delta=f"{imp:+.1f}%" if policy != "FCFS" else None,
                      delta_color="inverse")
            st.caption(f"Mean: {mean}s | P95: {p95}s | Max: {mx}s")
            if res.get("solve_time", 0) > 0:
                st.caption(f"Solver: {res['status']} in {res['solve_time']:.2f}s")


def show_mc_kpis(mc_results: dict):
    """Display Monte Carlo KPI cards."""
    policies = list(mc_results.keys())
    cols = st.columns(len(policies))

    baseline_mean = mc_results.get("FCFS", {}).get("total_delay", {}).get("mean", 0)

    for col, policy in zip(cols, policies):
        mc = mc_results[policy]
        total = mc["total_delay"]
        imp = compute_improvement(baseline_mean, total["mean"]) if policy != "FCFS" else 0

        with col:
            st.metric(
                f"{policy} — Mean Total Delay",
                f"{total['mean']:.0f}s",
                delta=f"{imp:+.1f}%" if policy != "FCFS" else None,
                delta_color="inverse",
            )
            st.caption(f"95% CI: ±{total['ci95']:.1f}s | σ={total['std']:.1f}s")


def show_environmental_impact(mc_results: dict):
    """Show fuel and CO2 savings."""
    if "FCFS" not in mc_results or "MILP" not in mc_results:
        return

    baseline = mc_results["FCFS"]["total_delay"]["mean"]
    optimized = mc_results["MILP"]["total_delay"]["mean"]
    savings = compute_fuel_savings(baseline, optimized)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Delay Saved / window", f"{savings['delay_saved_s']:.0f}s")
    with c2:
        st.metric("Fuel Saved / window", f"{savings['fuel_kg']:.1f} kg")
        st.caption(f"≈ {savings['fuel_kg_yearly']:,.0f} kg/year (8h peak × 365d)")
    with c3:
        st.metric("CO₂ Reduced / window", f"{savings['co2_kg']:.1f} kg")
        st.caption(f"≈ {savings['co2_kg_yearly']:,.0f} kg/year")
