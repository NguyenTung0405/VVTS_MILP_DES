"""
KPI computation, statistical tests, and environmental impact.
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


def compute_improvement(baseline: float, other: float) -> float:
    if baseline == 0:
        return 0.0
    return round((1 - other / baseline) * 100, 2)


def paired_t_test(delays_a: list, delays_b: list) -> dict:
    """Paired t-test: H0 = no difference between policies a and b."""
    if len(delays_a) < 2 or len(delays_b) < 2:
        return {"t_stat": 0, "p_value": 1.0, "significant": False, "interpretation": "Insufficient data"}

    t_stat, p_val = stats.ttest_rel(delays_a, delays_b)
    if p_val < 0.001:
        interp = "Highly significant (p < 0.001)"
    elif p_val < 0.01:
        interp = "Very significant (p < 0.01)"
    elif p_val < 0.05:
        interp = "Significant (p < 0.05)"
    else:
        interp = "Not significant (p >= 0.05)"

    return {
        "t_stat": round(float(t_stat), 4),
        "p_value": float(p_val),
        "significant": p_val < 0.05,
        "interpretation": interp,
    }


def compute_fuel_co2(delay_seconds: float) -> dict:
    fuel_kg = delay_seconds / 60 * cfg.FUEL_KG_PER_MIN_DELAY
    co2_kg = fuel_kg * cfg.CO2_KG_PER_KG_FUEL
    return {
        "fuel_kg": round(fuel_kg, 2),
        "co2_kg": round(co2_kg, 2),
    }


def compute_fuel_savings(baseline_delay: float, optimized_delay: float) -> dict:
    saved_delay = max(0, baseline_delay - optimized_delay)
    saved = compute_fuel_co2(saved_delay)
    peak_hours_per_day = 8
    saved["fuel_kg_yearly"] = round(saved["fuel_kg"] * peak_hours_per_day * 365, 0)
    saved["co2_kg_yearly"] = round(saved["co2_kg"] * peak_hours_per_day * 365, 0)
    saved["delay_saved_s"] = round(saved_delay, 1)
    return saved


def build_kpi_table(results: dict[str, dict]) -> pd.DataFrame:
    """Build comparison table from MC results of multiple policies."""
    rows = []
    for policy, mc in results.items():
        rows.append({
            "Policy": policy,
            "Mean Delay (s)": f"{mc['mean_delay']['mean']:.1f} ± {mc['mean_delay']['ci95']:.1f}",
            "P95 Delay (s)": f"{mc['p95_delay']['mean']:.1f} ± {mc['p95_delay']['ci95']:.1f}",
            "Max Delay (s)": f"{mc['max_delay']['mean']:.1f} ± {mc['max_delay']['ci95']:.1f}",
            "Total Delay (s)": f"{mc['total_delay']['mean']:.1f} ± {mc['total_delay']['ci95']:.1f}",
            "Max Queue": f"{mc['max_queue']['mean']:.1f}",
        })
    return pd.DataFrame(rows)


def build_deterministic_kpi(schedules: dict[str, dict]) -> pd.DataFrame:
    """Build comparison from deterministic solver outputs."""
    rows = []
    for policy, res in schedules.items():
        s = res["schedule"]
        rows.append({
            "Policy": policy,
            "Total Delay (s)": res["objective"],
            "Mean Delay (s)": round(s["delay"].mean(), 1),
            "Max Delay (s)": round(s["delay"].max(), 1),
            "P95 Delay (s)": round(s["delay"].quantile(0.95), 1),
            "N aircraft": len(s),
        })
    return pd.DataFrame(rows)
