"""Report-quality matplotlib charts (Vietnamese labels, seconds units).

Figures:
  1. Gantt/timeline of the FCFS and MILP schedules, distinguishing
     landings (25R), take-offs (25L) and 25L crossings.
  2. FCFS vs MILP KPI comparison bars.
  3. Monte Carlo total-delay distribution (boxplot FCFS vs MILP).
  4. Monte Carlo paired-difference histogram with the Student-t 95% CI
     of the mean difference.
All Monte Carlo figures are drawn from the per-replication DataFrame of
the current run — nothing is hard-coded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

COLOR_ARR = "#1f77b4"      # landing on 25R
COLOR_DEP = "#ff7f0e"      # take-off on 25L
COLOR_CROSS = "#2ca02c"    # crossing occupancy on 25L

ROWS = [("25R – hạ cánh (ARR)", "arr"),
        ("25L – cất cánh (DEP)", "dep"),
        ("25L – cắt ngang (ARR)", "cross")]


def _schedule_bars(sched: pd.DataFrame):
    arr, dep, cross = [], [], []
    for _, r in sched.iterrows():
        start = float(r["runway_interval_start"])
        width = float(r["runway_interval_end"]) - start
        if r["operation"] == "ARR":
            arr.append((start, width))
            cs = r.get("crossing_interval_start")
            ce = r.get("crossing_interval_end")
            if pd.notna(cs) and pd.notna(ce):
                cross.append((float(cs), float(ce) - float(cs)))
        else:
            dep.append((start, width))
    return {"arr": arr, "dep": dep, "cross": cross}


def build_gantt_figure(fcfs_sched: pd.DataFrame | None,
                       milp_sched: pd.DataFrame | None) -> Figure:
    fig = Figure(figsize=(11.5, 6.2), dpi=110)
    panels = [(name, sched) for name, sched in
              (("Lịch FCFS", fcfs_sched), ("Lịch MILP", milp_sched))
              if sched is not None]
    n = max(1, len(panels))
    axes = fig.subplots(n, 1, sharex=True) if n > 1 else [fig.subplots(1, 1)]

    for ax, (title, sched) in zip(np.atleast_1d(axes), panels):
        bars = _schedule_bars(sched)
        for row_idx, (label, key) in enumerate(ROWS):
            color = {"arr": COLOR_ARR, "dep": COLOR_DEP,
                     "cross": COLOR_CROSS}[key]
            hatch = "//" if key == "cross" else None
            ax.broken_barh(bars[key], (row_idx - 0.35, 0.7),
                           facecolors=color, edgecolor="black",
                           linewidth=0.4, hatch=hatch)
        ax.set_yticks(range(len(ROWS)))
        ax.set_yticklabels([r[0] for r in ROWS], fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    if panels:
        np.atleast_1d(axes)[-1].set_xlabel("Thời gian (giây)", fontsize=10)
    fig.suptitle("Biểu đồ chiếm dụng đường băng 25R/25L – "
                 "phân biệt hạ cánh, cất cánh và cắt ngang 25L",
                 fontsize=12)
    fig.legend(handles=[
        Patch(facecolor=COLOR_ARR, edgecolor="black", label="Hạ cánh 25R (ROT)"),
        Patch(facecolor=COLOR_DEP, edgecolor="black", label="Cất cánh 25L (ROT)"),
        Patch(facecolor=COLOR_CROSS, edgecolor="black", hatch="//",
              label="Cắt ngang 25L (τ = 45 giây)"),
    ], loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.16, hspace=0.35,
                        top=0.86)
    return fig


def build_kpi_figure(fcfs_kpis: dict | None, milp_kpis: dict | None) -> Figure:
    fig = Figure(figsize=(10.5, 5.2), dpi=110)
    ax = fig.subplots(1, 1)
    metrics = [("Tổng trễ", ("delay", "total")),
               ("Trễ trung bình", ("delay", "mean")),
               ("Trễ lớn nhất", ("delay", "max")),
               ("Trễ P95", ("delay", "p95")),
               ("Tổng chờ cắt", ("crossing_wait", "total")),
               ("Chờ cắt lớn nhất", ("crossing_wait", "max"))]

    def vals(k):
        out = []
        for _, (grp, met) in metrics:
            out.append(float(k.get(grp, {}).get(met, 0.0)) if k else 0.0)
        return out

    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w / 2, vals(fcfs_kpis), w, label="FCFS",
                color="#9467bd", edgecolor="black", linewidth=0.4)
    b2 = ax.bar(x + w / 2, vals(milp_kpis), w, label="MILP",
                color="#17becf", edgecolor="black", linewidth=0.4)
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=9,
                       rotation=12, ha="right")
    ax.set_ylabel("Giây", fontsize=10)
    ax.set_title("So sánh KPI lịch kế hoạch: FCFS và MILP (đơn vị: giây)",
                 fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.17)
    return fig


def build_mc_box_figure(per_rep: pd.DataFrame | None) -> Figure:
    """Boxplot: distribution of total execution delay per replication."""
    fig = Figure(figsize=(5.6, 4.4), dpi=110)
    ax = fig.subplots(1, 1)
    if per_rep is None or len(per_rep) == 0:
        ax.set_title("Chưa có kết quả Monte Carlo", fontsize=11)
        return fig
    data = [per_rep["fcfs_total_delay"].astype(float),
            per_rep["milp_total_delay"].astype(float)]
    bp = ax.boxplot(data, tick_labels=["FCFS", "MILP"], showmeans=True,
                    patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], ("#9467bd", "#17becf")):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("Tổng trễ thực hiện mỗi lần lặp (giây)", fontsize=10)
    ax.set_title(f"Phân bố tổng trễ qua {len(per_rep)} lần lặp Monte Carlo",
                 fontsize=11)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.10, top=0.90)
    return fig


def build_mc_diff_figure(per_rep: pd.DataFrame | None,
                         paired: dict | None) -> Figure:
    """Histogram of the paired differences Δ_r = D_FCFS,r − D_MILP,r with
    the mean and its paired Student-t 95% CI marked."""
    fig = Figure(figsize=(5.6, 4.4), dpi=110)
    ax = fig.subplots(1, 1)
    if per_rep is None or len(per_rep) == 0 or not paired:
        ax.set_title("Chưa có kết quả Monte Carlo", fontsize=11)
        return fig
    diff = (per_rep["fcfs_total_delay"]
            - per_rep["milp_total_delay"]).astype(float)
    ax.hist(diff, bins=min(20, max(5, len(diff) // 5)),
            color="#2ca02c", alpha=0.65, edgecolor="black", linewidth=0.4)
    ax.axvline(0.0, color="black", linewidth=1.2)
    mean = float(paired["diff_mean"])
    half = float(paired["diff_ci95_half"])
    ax.axvline(mean, color="#d62728", linewidth=1.6, linestyle="--",
               label=f"Trung bình Δ = {mean:.1f} s")
    ax.axvspan(mean - half, mean + half, color="#d62728", alpha=0.15,
               label=f"KTC 95% của trung bình Δ: "
                     f"[{mean - half:.1f}; {mean + half:.1f}] s")
    ymax = ax.get_ylim()[1]
    ax.annotate("Δ > 0: MILP tốt hơn", xy=(0.98, 0.97),
                xycoords="axes fraction", ha="right", va="top", fontsize=9)
    ax.set_xlabel("Chênh lệch ghép cặp Δ = trễ FCFS − trễ MILP (giây)",
                  fontsize=10)
    ax.set_ylabel("Số lần lặp", fontsize=10)
    ax.set_title("Phân bố chênh lệch ghép cặp FCFS − MILP", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.13, top=0.90)
    return fig
