"""
GUI-independent Matplotlib plotting helpers for Phase 2D.3.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


METRIC_LABELS = {
    "total_delay": "Tong do tre",
    "mean_delay": "Do tre trung binh",
    "p95_delay": "Do tre P95",
    "max_delay": "Do tre lon nhat",
    "throughput": "Thong luong",
    "runway_utilization": "Muc su dung duong bang",
    "solve_time": "Thoi gian giai",
    "wall_time": "Thoi gian chay",
    "n_reschedules": "So lan tai lap lich",
    "violation_count": "So vi pham",
}


def _new_figure(figsize=(9, 5)) -> Figure:
    fig = Figure(figsize=figsize, constrained_layout=True)
    FigureCanvasAgg(fig)
    return fig


def _metric_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric)


def _require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required column(s): {missing}")


def plot_schedule_gantt(
    planned_schedule: pd.DataFrame,
    actual_schedule: pd.DataFrame,
    policy_name: str,
    max_labels: int = 40,
) -> Figure:
    planned = planned_schedule.copy() if planned_schedule is not None else pd.DataFrame()
    actual = actual_schedule.copy() if actual_schedule is not None else pd.DataFrame()
    if len(planned):
        _require_columns(planned, ["flight_id", "runway", "planned_start"], "planned_schedule")
    if len(actual):
        _require_columns(actual, ["flight_id", "runway", "actual_start"], "actual_schedule")

    fig = _new_figure((11, 5))
    ax = fig.subplots()
    runways = ["25R", "25L"]
    y_base = {"25R": 20, "25L": 0}
    label_count = 0
    label_step = max(1, math.ceil(max(len(planned), len(actual), 1) / max_labels))

    for runway in runways:
        ax.broken_barh([(0, 0.01)], (y_base[runway], 8), facecolors="none")
        p = planned[planned["runway"] == runway].sort_values("planned_start") if len(planned) else pd.DataFrame()
        a = actual[actual["runway"] == runway].sort_values("actual_start") if len(actual) else pd.DataFrame()
        for idx, (_, row) in enumerate(p.iterrows()):
            start = float(row["planned_start"])
            width = 18.0
            ax.broken_barh([(start, width)], (y_base[runway] + 4.5, 2.5),
                           facecolors="#8fb8de", edgecolors="#2f5f8f", alpha=0.75)
            if idx % label_step == 0:
                ax.text(start, y_base[runway] + 7.5, str(row["flight_id"]),
                        fontsize=7, rotation=45, ha="left", va="bottom")
                label_count += 1
        for idx, (_, row) in enumerate(a.iterrows()):
            start = float(row["actual_start"])
            end = row.get("actual_end", np.nan)
            width = max(6.0, float(end) - start) if pd.notna(end) else 18.0
            ax.broken_barh([(start, width)], (y_base[runway] + 0.8, 2.8),
                           facecolors="#f2a65a", edgecolors="#8a4b12", alpha=0.85)
            if idx % label_step == 0 and label_count < max_labels * 2:
                ax.text(start, y_base[runway] - 0.2, str(row["flight_id"]),
                        fontsize=7, rotation=45, ha="left", va="top")

    ax.set_yticks([y_base["25L"] + 4, y_base["25R"] + 4])
    ax.set_yticklabels(["25L DEP", "25R ARR"])
    ax.set_xlabel("Thoi gian (giay)")
    ax.set_title(f"Gantt planned vs actual - {policy_name}")
    ax.grid(True, axis="x", alpha=0.3)
    ax.plot([], [], color="#8fb8de", linewidth=6, label="Planned")
    ax.plot([], [], color="#f2a65a", linewidth=6, label="Actual")
    ax.legend(loc="upper right")
    return fig


def _policy_metric_values(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    if table is None or len(table) == 0:
        raise ValueError("metrics table is empty")
    if {"policy", "metric", "mean"}.issubset(table.columns):
        data = table[table["metric"] == metric][["policy", "mean"]].copy()
        data = data.rename(columns={"mean": metric})
    elif {"policy", metric}.issubset(table.columns):
        data = table[["policy", metric]].copy()
        if "comparison_eligible" in table.columns:
            data = table[table["comparison_eligible"] == True][["policy", metric]].copy()  # noqa: E712
        elif "success" in table.columns:
            data = table[table["success"] == True][["policy", metric]].copy()  # noqa: E712
        data = data.groupby("policy", as_index=False)[metric].mean()
    else:
        raise ValueError(f"Metric {metric!r} not found in metrics table")
    if len(data) == 0:
        raise ValueError(f"Metric {metric!r} has no successful data")
    return data


def plot_policy_comparison(metrics_table: pd.DataFrame, metric: str = "mean_delay") -> Figure:
    data = _policy_metric_values(metrics_table, metric)
    fig = _new_figure((8, 4.5))
    ax = fig.subplots()
    ax.bar(data["policy"], data[metric], color="#5d8cc1")
    ax.set_title(f"So sanh KPI theo policy - {_metric_label(metric)}")
    ax.set_ylabel(_metric_label(metric))
    ax.set_xlabel("Policy")
    ax.grid(True, axis="y", alpha=0.3)
    return fig


def plot_metric_distribution(
    raw_results: pd.DataFrame,
    metric: str,
    noise_profile: str | None = None,
) -> Figure:
    _require_columns(raw_results, ["policy", "noise_profile", metric], "raw_results")
    data = raw_results.copy()
    if "success" in data.columns:
        data = data[data["success"] == True]  # noqa: E712
    if noise_profile is not None:
        data = data[data["noise_profile"] == noise_profile]
    if len(data) == 0:
        raise ValueError(f"No successful raw result data for metric {metric!r}")

    groups = []
    labels = []
    for (profile, policy), group in data.groupby(["noise_profile", "policy"], dropna=False):
        values = pd.to_numeric(group[metric], errors="coerce").dropna()
        if len(values):
            groups.append(values.to_numpy())
            labels.append(f"{policy}\n{profile}")
    if not groups:
        raise ValueError(f"Metric {metric!r} has no numeric data")

    fig = _new_figure((max(8, len(groups) * 1.2), 5))
    ax = fig.subplots()
    ax.boxplot(groups, labels=labels, patch_artist=True)
    ax.set_title(f"Phan phoi Monte Carlo - {_metric_label(metric)}")
    ax.set_ylabel(_metric_label(metric))
    ax.grid(True, axis="y", alpha=0.3)
    return fig


def plot_metric_with_ci(summary: pd.DataFrame, metric: str) -> Figure:
    _require_columns(summary, ["policy", "metric", "mean", "ci95_low", "ci95_high"], "summary")
    data = summary[summary["metric"] == metric].copy()
    if len(data) == 0:
        raise ValueError(f"Metric {metric!r} not found in summary")
    data = data.sort_values(["noise_profile", "policy"]) if "noise_profile" in data.columns else data.sort_values("policy")
    labels = [
        f"{row['policy']}\n{row.get('noise_profile', '')}".strip()
        for _, row in data.iterrows()
    ]
    mean = pd.to_numeric(data["mean"], errors="coerce")
    low = pd.to_numeric(data["ci95_low"], errors="coerce")
    high = pd.to_numeric(data["ci95_high"], errors="coerce")
    lower_err = (mean - low).fillna(0)
    upper_err = (high - mean).fillna(0)

    fig = _new_figure((max(8, len(data) * 1.1), 5))
    ax = fig.subplots()
    ax.bar(range(len(data)), mean, color="#6aa56a")
    ax.errorbar(range(len(data)), mean, yerr=[lower_err, upper_err],
                fmt="none", ecolor="#1f4d1f", capsize=4)
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(_metric_label(metric))
    ax.set_title(f"Mean va CI95 - {_metric_label(metric)}")
    ax.grid(True, axis="y", alpha=0.3)
    return fig


def plot_paired_policy_delta(
    paired_summary: pd.DataFrame,
    metric: str = "mean_delay",
    baseline: str = "fcfs",
) -> Figure:
    _require_columns(paired_summary, ["comparison_policy", "metric", "mean_delta"], "paired_summary")
    data = paired_summary[paired_summary["metric"] == metric].copy()
    if len(data) == 0:
        raise ValueError(f"Metric {metric!r} not found in paired summary")
    data = data.sort_values(["noise_profile", "comparison_policy"]) if "noise_profile" in data.columns else data
    labels = [
        f"{row['comparison_policy']}\n{row.get('noise_profile', '')}".strip()
        for _, row in data.iterrows()
    ]
    colors = ["#5ca36b" if value < 0 else "#c45f5f" for value in data["mean_delta"]]
    fig = _new_figure((max(8, len(data) * 1.1), 5))
    ax = fig.subplots()
    ax.bar(range(len(data)), data["mean_delta"], color=colors)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(f"Delta ({metric}) = comparison - {baseline}")
    ax.set_title("Delta < 0 tot hon FCFS; Delta > 0 kem hon FCFS")
    ax.grid(True, axis="y", alpha=0.3)
    return fig


def plot_rolling_timeline(epoch_log: pd.DataFrame) -> Figure:
    _require_columns(epoch_log, [
        "epoch_index", "n_executed", "n_committed", "n_planned",
        "n_future", "solve_time",
    ], "epoch_log")
    if len(epoch_log) == 0:
        raise ValueError("epoch_log is empty")
    data = epoch_log.sort_values("epoch_index")
    x = data["epoch_index"].to_numpy()
    fig = _new_figure((10, 5))
    ax = fig.subplots()
    ax.plot(x, data["n_executed"], marker="o", label="EXECUTED")
    ax.plot(x, data["n_committed"], marker="o", label="COMMITTED")
    ax.plot(x, data["n_planned"], marker="o", label="PLANNED")
    ax.plot(x, data["n_future"], marker="o", label="FUTURE")
    ax2 = ax.twinx()
    ax2.plot(x, data["solve_time"], color="#8a5fbf", linestyle="--", label="solve_time")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("So flight")
    ax2.set_ylabel("Thoi gian giai (s)")
    ax.set_title("Rolling horizon timeline")
    ax.grid(True, axis="y", alpha=0.3)
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="best")
    return fig
