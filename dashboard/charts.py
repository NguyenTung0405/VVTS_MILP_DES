"""
Plotly charts: histogram, box plot, sensitivity, throughput, delay bars.
"""

from __future__ import annotations
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

POLICY_COLORS = {
    "FCFS": "#EF4444",
    "CPS": "#F59E0B",
    "MILP": "#3B82F6",
}


def plotly_delay_histogram(mc_results: dict, title: str = "Delay Distribution (Monte Carlo)") -> go.Figure:
    fig = go.Figure()
    for policy, mc in mc_results.items():
        fig.add_trace(go.Histogram(
            x=mc["raw_total_delays"],
            name=policy,
            marker_color=POLICY_COLORS.get(policy, "#999"),
            opacity=0.6,
            nbinsx=20,
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Total Delay (seconds)",
        yaxis_title="Frequency",
        barmode="overlay",
        height=350,
        margin=dict(l=50, r=20, t=40, b=40),
    )
    return fig


def plotly_delay_boxplot(mc_results: dict, title: str = "Delay Comparison") -> go.Figure:
    fig = go.Figure()
    for policy, mc in mc_results.items():
        fig.add_trace(go.Box(
            y=mc["raw_total_delays"],
            name=policy,
            marker_color=POLICY_COLORS.get(policy, "#999"),
            boxmean="sd",
        ))
    fig.update_layout(
        title=title,
        yaxis_title="Total Delay (seconds)",
        height=350,
        margin=dict(l=50, r=20, t=40, b=40),
    )
    return fig


def plotly_delay_bars(schedules: dict) -> go.Figure:
    """Per-aircraft delay comparison across policies."""
    fig = go.Figure()
    for policy, res in schedules.items():
        sched = res["schedule"].sort_values("target")
        fig.add_trace(go.Bar(
            x=sched["id"],
            y=sched["delay"],
            name=policy,
            marker_color=POLICY_COLORS.get(policy, "#999"),
            opacity=0.8,
        ))
    fig.update_layout(
        title="Per-Aircraft Delay",
        xaxis_title="Aircraft",
        yaxis_title="Delay (seconds)",
        barmode="group",
        height=350,
        margin=dict(l=50, r=20, t=40, b=40),
    )
    return fig


def plotly_sensitivity(sensitivity_results: dict, title: str = "Sensitivity Analysis") -> go.Figure:
    """Line chart: mean total delay vs noise σ, one line per policy."""
    fig = go.Figure()

    noise_levels = sorted(sensitivity_results.keys())

    policies = set()
    for ns in noise_levels:
        policies.update(sensitivity_results[ns].keys())

    for policy in sorted(policies):
        means = []
        ci_lo = []
        ci_hi = []
        for ns in noise_levels:
            if policy in sensitivity_results[ns]:
                mc = sensitivity_results[ns][policy]
                m = mc["total_delay"]["mean"]
                ci = mc["total_delay"]["ci95"]
                means.append(m)
                ci_lo.append(m - ci)
                ci_hi.append(m + ci)
            else:
                means.append(None)
                ci_lo.append(None)
                ci_hi.append(None)

        color = POLICY_COLORS.get(policy, "#999")

        fig.add_trace(go.Scatter(
            x=noise_levels, y=ci_hi, mode="lines",
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=noise_levels, y=ci_lo, mode="lines",
            line=dict(width=0), fill="tonexty",
            fillcolor=color.replace(")", ", 0.15)").replace("rgb", "rgba") if "rgb" in color else f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.15)",
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=noise_levels, y=means, mode="lines+markers",
            name=policy, line=dict(color=color, width=2),
            marker=dict(size=6),
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Noise σ (seconds)",
        yaxis_title="Mean Total Delay (seconds)",
        height=380,
        margin=dict(l=50, r=20, t=40, b=40),
    )
    return fig


def plotly_improvement_bars(schedules: dict) -> go.Figure:
    """Bar chart showing % improvement vs FCFS baseline."""
    if "FCFS" not in schedules:
        return go.Figure()

    baseline = schedules["FCFS"]["objective"]
    if baseline == 0:
        return go.Figure()

    policies = [p for p in schedules if p != "FCFS"]
    improvements = [(1 - schedules[p]["objective"] / baseline) * 100 for p in policies]
    colors = [POLICY_COLORS.get(p, "#999") for p in policies]

    fig = go.Figure(go.Bar(
        x=policies,
        y=improvements,
        marker_color=colors,
        text=[f"{v:.1f}%" for v in improvements],
        textposition="outside",
    ))
    fig.update_layout(
        title="Delay Reduction vs FCFS",
        yaxis_title="Improvement (%)",
        height=300,
        margin=dict(l=50, r=20, t=40, b=40),
    )
    return fig


def plotly_mc_distribution(mc_results: dict) -> go.Figure:
    """Combined histogram + box plot subplots."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Distribution", "Box Plot"])

    for policy, mc in mc_results.items():
        color = POLICY_COLORS.get(policy, "#999")
        fig.add_trace(go.Histogram(
            x=mc["raw_total_delays"], name=policy,
            marker_color=color, opacity=0.6, nbinsx=15,
            showlegend=True, legendgroup=policy,
        ), row=1, col=1)
        fig.add_trace(go.Box(
            y=mc["raw_total_delays"], name=policy,
            marker_color=color, boxmean="sd",
            showlegend=False, legendgroup=policy,
        ), row=1, col=2)

    fig.update_layout(
        barmode="overlay", height=350,
        margin=dict(l=50, r=20, t=40, b=40),
    )
    fig.update_xaxes(title_text="Total Delay (s)", row=1, col=1)
    fig.update_yaxes(title_text="Frequency", row=1, col=1)
    fig.update_yaxes(title_text="Total Delay (s)", row=1, col=2)
    return fig
