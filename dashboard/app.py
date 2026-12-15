"""
VVTS MILP-DES Runway Scheduling — Streamlit Dashboard
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import numpy as np

import config as cfg
from data.generate_synthetic import generate_aircraft_data, load_from_csv
from models.policies import get_schedule
from models.milp_solver import verify_schedule
from models.rolling_horizon import run_rolling_horizon
from models.des_simulator import run_monte_carlo
from analysis.statistics import (
    paired_t_test, compute_improvement, build_kpi_table,
    build_deterministic_kpi, compute_fuel_savings,
)
from analysis.monte_carlo import run_all_policies, run_sensitivity
from dashboard.gantt import plotly_gantt, plotly_gantt_comparison
from dashboard.charts import (
    plotly_delay_histogram, plotly_delay_boxplot, plotly_delay_bars,
    plotly_sensitivity, plotly_improvement_bars, plotly_mc_distribution,
)
from dashboard.kpi_cards import show_deterministic_kpis, show_mc_kpis, show_environmental_impact

# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="VVTS MILP-DES Runway Scheduling",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("✈️ VVTS Runway Scheduling — MILP-DES Simulation")
st.caption("Dependent parallel runways 25R (ARR) / 25L (DEP) — Tan Son Nhat VVTS")

# ── Sidebar ──────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Configuration")

tab_mode = st.sidebar.radio("Data Source", ["Synthetic", "CSV Upload"])

if tab_mode == "Synthetic":
    n_aircraft = st.sidebar.slider("Number of aircraft", 5, 60, cfg.DEFAULT_N_AIRCRAFT, step=5)
    seed = st.sidebar.number_input("Random seed", 0, 9999, 42)
    op_split = st.sidebar.slider("Arrival ratio", 0.3, 0.7, cfg.DEFAULT_OP_SPLIT, 0.05)
else:
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    n_aircraft = 0

st.sidebar.markdown("---")
st.sidebar.subheader("Solver")
time_limit = st.sidebar.slider("CBC time limit (s)", 10, 120, cfg.CBC_TIME_LIMIT, 10)
warm_start = st.sidebar.checkbox("Warm-start from FCFS", value=True)
cps_k = st.sidebar.slider("CPS position shift limit", 1, 5, cfg.DEFAULT_CPS_K)

st.sidebar.markdown("---")
st.sidebar.subheader("Monte Carlo DES")
n_reps = st.sidebar.slider("Replications", 10, 300, cfg.DEFAULT_MC_REPS, 10)
noise_std = st.sidebar.slider("Noise σ (seconds)", 0, 120, cfg.DEFAULT_NOISE_STD, 10)

# ── Load data ────────────────────────────────────────────────────────
@st.cache_data
def _gen(n, seed, op_split):
    return generate_aircraft_data(n, seed=seed, op_split=op_split)

if tab_mode == "Synthetic":
    df = _gen(n_aircraft, seed, op_split)
elif uploaded is not None:
    df = load_from_csv(uploaded)
else:
    st.info("Upload a CSV file to begin.")
    st.stop()

# ── Main tabs ────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data", "🔧 Optimization", "🎲 DES Validation",
    "📈 Comparison", "🔬 Sensitivity",
])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1: DATA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab1:
    st.subheader("Aircraft Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Aircraft", len(df))
    c2.metric("Arrivals", len(df[df["operation"] == "ARR"]))
    c3.metric("Departures", len(df[df["operation"] == "DEP"]))

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.dataframe(df, use_container_width=True, height=400)
    with col_right:
        import plotly.express as px
        recat_counts = df["recat"].value_counts().reset_index()
        recat_counts.columns = ["RECAT", "Count"]
        fig_pie = px.pie(recat_counts, values="Count", names="RECAT",
                         title="RECAT Distribution", hole=0.3)
        st.plotly_chart(fig_pie, use_container_width=True)

        op_counts = df["operation"].value_counts().reset_index()
        op_counts.columns = ["Operation", "Count"]
        fig_op = px.pie(op_counts, values="Count", names="Operation",
                        title="ARR / DEP Split", hole=0.3)
        st.plotly_chart(fig_op, use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2: OPTIMIZATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    st.subheader("Deterministic Optimization")

    if st.button("▶ Run All Schedulers", type="primary", key="run_opt"):
        with st.spinner("Solving FCFS..."):
            fcfs = get_schedule(df, "FCFS")
        with st.spinner("Solving CPS..."):
            cps = get_schedule(df, "CPS", k=cps_k)
        with st.spinner("Solving MILP..."):
            milp = get_schedule(df, "MILP", time_limit=time_limit, warm_start=warm_start)

        st.session_state["schedules"] = {"FCFS": fcfs, "CPS": cps}
        if milp:
            st.session_state["schedules"]["MILP"] = milp
            violations = verify_schedule(milp, df)
            st.session_state["violations"] = violations
        else:
            st.warning("MILP solver returned no feasible solution.")

    if "schedules" in st.session_state:
        schedules = st.session_state["schedules"]
        show_deterministic_kpis(schedules)

        if "violations" in st.session_state:
            v = st.session_state["violations"]
            if len(v) == 0:
                st.success("✅ All constraints satisfied (0 violations)")
            else:
                st.error(f"❌ {len(v)} constraint violations found")
                for vv in v[:10]:
                    st.text(f"  {vv}")

        st.markdown("---")
        st.subheader("Gantt Chart — FCFS vs MILP")
        gantt_policies = {p: s["schedule"] for p, s in schedules.items()
                         if p in ("FCFS", "MILP")}
        if gantt_policies:
            fig_gantt = plotly_gantt_comparison(gantt_policies)
            st.plotly_chart(fig_gantt, use_container_width=True)

        st.subheader("Per-Aircraft Delay")
        fig_bars = plotly_delay_bars(schedules)
        st.plotly_chart(fig_bars, use_container_width=True)

        st.subheader("Improvement vs FCFS")
        fig_imp = plotly_improvement_bars(schedules)
        st.plotly_chart(fig_imp, use_container_width=True)

        st.subheader("Schedule Tables")
        for policy in schedules:
            with st.expander(f"{policy} Schedule"):
                st.dataframe(schedules[policy]["schedule"], use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3: DES VALIDATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab3:
    st.subheader("Monte Carlo DES Validation")

    if "schedules" not in st.session_state:
        st.info("Run Optimization (Tab 2) first.")
        st.stop()

    if st.button("▶ Run Monte Carlo", type="primary", key="run_mc"):
        schedules = st.session_state["schedules"]
        progress = st.progress(0, text="Running DES replications...")

        mc_results = {}
        policies = list(schedules.keys())
        total = len(policies) * n_reps

        for policy in policies:
            sched = schedules[policy]

            def _progress(rep, n, _p=policy):
                done = sum(n_reps for p2 in policies if p2 in mc_results) + rep
                progress.progress(done / total, text=f"{_p}: replication {rep}/{n}")

            mc = run_monte_carlo(df, sched["schedule"], n_reps=n_reps,
                                 noise_std=noise_std, progress_cb=_progress)
            mc_results[policy] = mc

        progress.empty()
        st.session_state["mc_results"] = mc_results

    if "mc_results" in st.session_state:
        mc_results = st.session_state["mc_results"]
        show_mc_kpis(mc_results)

        st.markdown("---")
        st.subheader("KPI Table")
        kpi_tbl = build_kpi_table(mc_results)
        st.dataframe(kpi_tbl, use_container_width=True)

        st.subheader("Distribution & Box Plot")
        fig_dist = plotly_mc_distribution(mc_results)
        st.plotly_chart(fig_dist, use_container_width=True)

        if "FCFS" in mc_results and "MILP" in mc_results:
            st.subheader("Paired t-test: FCFS vs MILP")
            test = paired_t_test(
                mc_results["FCFS"]["raw_total_delays"],
                mc_results["MILP"]["raw_total_delays"],
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("t-statistic", f"{test['t_stat']:.4f}")
            c2.metric("p-value", f"{test['p_value']:.2e}")
            c3.metric("Result", test["interpretation"])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4: COMPARISON
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab4:
    st.subheader("Policy Comparison Dashboard")

    if "schedules" not in st.session_state:
        st.info("Run Optimization (Tab 2) first.")
        st.stop()

    schedules = st.session_state["schedules"]

    st.markdown("### Deterministic Results")
    det_kpi = build_deterministic_kpi(schedules)
    st.dataframe(det_kpi, use_container_width=True)

    if "mc_results" in st.session_state:
        mc_results = st.session_state["mc_results"]
        st.markdown("### Stochastic Results (Monte Carlo)")
        show_mc_kpis(mc_results)

        st.markdown("### Environmental Impact")
        show_environmental_impact(mc_results)

        st.markdown("---")
        st.markdown("### Summary")
        if "FCFS" in mc_results and "MILP" in mc_results:
            imp = compute_improvement(
                mc_results["FCFS"]["total_delay"]["mean"],
                mc_results["MILP"]["total_delay"]["mean"],
            )
            test = paired_t_test(
                mc_results["FCFS"]["raw_total_delays"],
                mc_results["MILP"]["raw_total_delays"],
            )
            savings = compute_fuel_savings(
                mc_results["FCFS"]["total_delay"]["mean"],
                mc_results["MILP"]["total_delay"]["mean"],
            )

            st.markdown(f"""
**Key Findings:**
- MILP reduces total delay by **{imp:.1f}%** compared to FCFS baseline
- Statistical significance: **{test['interpretation']}** (p = {test['p_value']:.2e})
- Fuel savings: **{savings['fuel_kg']:.1f} kg/window** → ≈{savings['fuel_kg_yearly']:,.0f} kg/year
- CO₂ reduction: **{savings['co2_kg']:.1f} kg/window** → ≈{savings['co2_kg_yearly']:,.0f} kg/year
            """)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 5: SENSITIVITY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab5:
    st.subheader("Sensitivity Analysis — Noise σ Sweep")

    noise_input = st.text_input(
        "Noise levels σ (comma-separated seconds)",
        value=", ".join(str(x) for x in cfg.DEFAULT_NOISE_LEVELS),
    )
    sens_reps = st.slider("Replications per level", 10, 100, 30, 10, key="sens_reps")

    if st.button("▶ Run Sensitivity", type="primary", key="run_sens"):
        try:
            noise_levels = [int(x.strip()) for x in noise_input.split(",")]
        except ValueError:
            st.error("Invalid noise levels. Use comma-separated integers.")
            st.stop()

        progress = st.progress(0, text="Starting sensitivity sweep...")

        def _progress(done, total, label):
            progress.progress(done / total, text=f"{label}: {done}/{total}")

        result = run_sensitivity(
            df, noise_levels=noise_levels, n_reps=sens_reps,
            cps_k=cps_k, progress_cb=_progress,
        )
        progress.empty()
        st.session_state["sensitivity"] = result

    if "sensitivity" in st.session_state:
        sens = st.session_state["sensitivity"]

        fig_sens = plotly_sensitivity(sens["sensitivity"])
        st.plotly_chart(fig_sens, use_container_width=True)

        st.subheader("Detail Table")
        rows = []
        for ns in sorted(sens["sensitivity"].keys()):
            row = {"σ (s)": ns}
            for policy, mc in sens["sensitivity"][ns].items():
                row[f"{policy} Mean Delay"] = f"{mc['total_delay']['mean']:.1f}"
                if "FCFS" in sens["sensitivity"][ns]:
                    baseline = sens["sensitivity"][ns]["FCFS"]["total_delay"]["mean"]
                    imp = compute_improvement(baseline, mc["total_delay"]["mean"])
                    row[f"{policy} vs FCFS"] = f"{imp:+.1f}%"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        noise_levels_sorted = sorted(sens["sensitivity"].keys())
        if "FCFS" in sens["sensitivity"][noise_levels_sorted[0]] and "MILP" in sens["sensitivity"][noise_levels_sorted[0]]:
            improvements = []
            for ns in noise_levels_sorted:
                b = sens["sensitivity"][ns]["FCFS"]["total_delay"]["mean"]
                m = sens["sensitivity"][ns]["MILP"]["total_delay"]["mean"]
                improvements.append(compute_improvement(b, m))

            best_ns = noise_levels_sorted[np.argmax(improvements)]
            worst_ns = noise_levels_sorted[np.argmin(improvements)]

            st.markdown(f"""
**Observations:**
- Best MILP advantage at **σ = {best_ns}s** ({max(improvements):.1f}% improvement)
- Worst at **σ = {worst_ns}s** ({min(improvements):.1f}% improvement)
- As noise increases, the gap between MILP and FCFS {"narrows" if improvements[-1] < improvements[0] else "widens"}
            """)

            if min(improvements) < 5.0:
                st.warning(f"⚠️ MILP advantage drops below 5% at σ = {worst_ns}s — schedule robustness limit.")
