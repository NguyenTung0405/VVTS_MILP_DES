"""
Plotly Gantt chart for runway timeline visualization.
"""

from __future__ import annotations
import plotly.graph_objects as go
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg

RECAT_COLORS = {
    "A": "#E57373",
    "B": "#FFB74D",
    "C": "#AFA9EC",
    "D": "#85B7EB",
    "E": "#9FE1CB",
    "F": "#FAC775",
}


def plotly_gantt(schedule: pd.DataFrame, title: str = "Runway Timeline") -> go.Figure:
    """Side-by-side Gantt: each aircraft = horizontal bar on its runway row."""
    fig = go.Figure()

    rwy_y = {"25R": 1, "25L": 0}
    sched = schedule.sort_values("scheduled_time")

    for _, row in sched.iterrows():
        rot = cfg.ROT_MEAN.get(row["recat"], 50)
        start = row["scheduled_time"]
        end = start + rot
        y = rwy_y[row["runway"]]
        color = RECAT_COLORS.get(row["recat"], "#999")

        fig.add_trace(go.Bar(
            x=[rot],
            y=[row["runway"]],
            base=[start],
            orientation="h",
            marker_color=color,
            name=row["recat"],
            showlegend=False,
            hovertemplate=(
                f"<b>{row['id']}</b> ({row['recat']})<br>"
                f"Op: {row['operation']}<br>"
                f"Target: {row['target']:.0f}s<br>"
                f"Scheduled: {start:.0f}s<br>"
                f"Delay: {row['delay']:.0f}s<br>"
                f"ROT: {rot}s<extra></extra>"
            ),
        ))

    for cat, color in RECAT_COLORS.items():
        if cat in schedule["recat"].values:
            fig.add_trace(go.Bar(
                x=[0], y=["25R"], base=[0], orientation="h",
                marker_color=color, name=f"Cat {cat}", showlegend=True,
                visible="legendonly" if cat in ("A", "B") else True,
            ))

    fig.update_layout(
        title=title,
        xaxis_title="Time (seconds)",
        yaxis_title="Runway",
        barmode="overlay",
        height=280,
        margin=dict(l=60, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


def plotly_gantt_comparison(
    schedules: dict[str, pd.DataFrame],
    titles: dict[str, str] | None = None,
) -> go.Figure:
    """Stacked Gantt charts for multiple policies."""
    from plotly.subplots import make_subplots

    policies = list(schedules.keys())
    n = len(policies)
    if titles is None:
        titles = {p: p for p in policies}

    fig = make_subplots(
        rows=n, cols=1,
        subplot_titles=[titles.get(p, p) for p in policies],
        shared_xaxes=True,
        vertical_spacing=0.08,
    )

    legend_added = set()

    for idx, policy in enumerate(policies):
        sched = schedules[policy].sort_values("scheduled_time")
        row = idx + 1

        for _, r in sched.iterrows():
            rot = cfg.ROT_MEAN.get(r["recat"], 50)
            start = r["scheduled_time"]
            color = RECAT_COLORS.get(r["recat"], "#999")
            show = r["recat"] not in legend_added

            fig.add_trace(go.Bar(
                x=[rot], y=[r["runway"]], base=[start], orientation="h",
                marker_color=color, name=f"Cat {r['recat']}",
                showlegend=show,
                legendgroup=r["recat"],
                hovertemplate=(
                    f"<b>{r['id']}</b> ({r['recat']})<br>"
                    f"Delay: {r['delay']:.0f}s<extra></extra>"
                ),
            ), row=row, col=1)

            if show:
                legend_added.add(r["recat"])

    fig.update_layout(
        barmode="overlay",
        height=220 * n,
        margin=dict(l=60, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(title_text="Time (seconds)", row=n, col=1)

    return fig
