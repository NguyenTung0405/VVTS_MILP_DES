"""Chapter 3 v3 mandatory unit tests (muc 3.7 / yeu cau muc 9).

Test 1: one ARR + one DEP  — force x=1 (cross first) and x=0 (take-off
        first), compare with the free solve, check 25L never overlaps.
Test 2: two ARR            — crossing order equals landing order (FIFO)
        and crossings are >= tau_cross = 45 s apart.
Test 3: two ARR + two DEP  — export all four 25L occupancy intervals and
        programmatically check that no pair overlaps.
Test 4: full 50-flight instance — solver reaches a solution (or reports a
        legitimate status), independent verifier returns no violations,
        variable/constraint counts match Chapter 3 (1997 vars, 4324 rows).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chapter3.params import Chapter3Params, rot
from chapter3.milp import solve_milp_ch3, SolveStatus
from chapter3.fcfs import solve_fcfs_ch3
from chapter3.verify import verify_schedule_ch3
from chapter3.des import run_des_ch3
from chapter3.dataset import load_dataset, N_ARR, N_DEP

P = Chapter3Params()


def _mk_df(rows: list[dict]) -> pd.DataFrame:
    out = []
    for r in rows:
        t = r["target"]
        out.append({
            "id": r["id"], "recat": r.get("recat", "D"),
            "operation": r["op"],
            "runway": "25R" if r["op"] == "ARR" else "25L",
            "earliest": t, "target": t, "latest": t + 600,
            "weight": 1.0,
        })
    return pd.DataFrame(out)


def _25L_intervals(sched: pd.DataFrame, p: Chapter3Params):
    ivs = []
    for _, r in sched.iterrows():
        if r["operation"] == "DEP":
            ivs.append((float(r["runway_interval_start"]),
                        float(r["runway_interval_end"]), f"{r['id']}:TKOF"))
        elif not np.isnan(r["crossing_interval_start"]):
            ivs.append((float(r["crossing_interval_start"]),
                        float(r["crossing_interval_end"]), f"{r['id']}:CROSS"))
    return ivs


def _assert_no_overlap(ivs, tol=0.51):
    for a in range(len(ivs)):
        for b in range(a + 1, len(ivs)):
            s1, e1, n1 = ivs[a]
            s2, e2, n2 = ivs[b]
            assert not (s1 < e2 - tol and s2 < e1 - tol), \
                f"25L overlap: {n1} [{s1},{e1}] vs {n2} [{s2},{e2}]"


# ── Test 1: one ARR + one DEP ─────────────────────────────────────────────

class TestOneArrOneDep:
    df = _mk_df([
        {"id": "A1", "op": "ARR", "target": 0},
        {"id": "D1", "op": "DEP", "target": 100},
    ])

    def test_forced_x1_cross_before_takeoff(self):
        res = solve_milp_ch3(self.df, P, fix_x={("A1", "D1"): 1})
        assert res["status"] == SolveStatus.OPTIMAL.value
        s = res["schedule"].set_index("id")
        c_end = s.loc["A1", "crossing_interval_end"]
        t_dep = s.loc["D1", "scheduled_time"]
        assert t_dep >= c_end - 0.51, "x=1 must mean cross first, then take off"
        _assert_no_overlap(_25L_intervals(res["schedule"], P))
        assert verify_schedule_ch3(res["schedule"], self.df, P) == []

    def test_forced_x0_takeoff_before_cross(self):
        res = solve_milp_ch3(self.df, P, fix_x={("A1", "D1"): 0})
        assert res["status"] == SolveStatus.OPTIMAL.value
        s = res["schedule"].set_index("id")
        c_start = s.loc["A1", "crossing_interval_start"]
        dep_end = s.loc["D1", "runway_interval_end"]
        assert c_start >= dep_end - 0.51, "x=0 must mean take off first, then cross"
        _assert_no_overlap(_25L_intervals(res["schedule"], P))
        assert verify_schedule_ch3(res["schedule"], self.df, P) == []

    def test_free_solve_matches_best_forced_case(self):
        free = solve_milp_ch3(self.df, P)
        forced1 = solve_milp_ch3(self.df, P, fix_x={("A1", "D1"): 1})
        forced0 = solve_milp_ch3(self.df, P, fix_x={("A1", "D1"): 0})
        assert free["status"] == SolveStatus.OPTIMAL.value
        best_forced = min(forced1["objective"], forced0["objective"])
        assert free["objective"] <= best_forced + 0.2
        assert abs(free["objective"] - best_forced) <= 0.2, \
            "free optimum must equal the better of the two forced orderings"
        _assert_no_overlap(_25L_intervals(free["schedule"], P))


# ── Test 2: two ARR ───────────────────────────────────────────────────────

class TestTwoArr:
    df = _mk_df([
        {"id": "A1", "op": "ARR", "target": 0},
        {"id": "A2", "op": "ARR", "target": 30},
    ])

    def test_crossing_order_follows_landing_order(self):
        res = solve_milp_ch3(self.df, P)
        assert res["status"] == SolveStatus.OPTIMAL.value
        s = res["schedule"].set_index("id")
        assert s.loc["A1", "scheduled_time"] < s.loc["A2", "scheduled_time"]
        assert s.loc["A1", "crossing_time"] < s.loc["A2", "crossing_time"], \
            "R5c/FIFO: crossing order must equal landing order"

    def test_crossings_at_least_tau_apart(self):
        res = solve_milp_ch3(self.df, P)
        s = res["schedule"].set_index("id")
        gap = s.loc["A2", "crossing_time"] - s.loc["A1", "crossing_time"]
        assert gap >= P.tau_cross - 0.51, \
            f"crossings must be >= {P.tau_cross}s apart, got {gap:.1f}s"
        assert verify_schedule_ch3(res["schedule"], self.df, P) == []


# ── Test 3: two ARR + two DEP ─────────────────────────────────────────────

class TestTwoArrTwoDep:
    df = _mk_df([
        {"id": "A1", "op": "ARR", "target": 0},
        {"id": "D1", "op": "DEP", "target": 60},
        {"id": "A2", "op": "ARR", "target": 120},
        {"id": "D2", "op": "DEP", "target": 180},
    ])

    def test_four_25L_intervals_no_pair_overlaps(self):
        res = solve_milp_ch3(self.df, P)
        assert res["status"] == SolveStatus.OPTIMAL.value
        ivs = _25L_intervals(res["schedule"], P)
        assert len(ivs) == 4, "expected 2 take-off + 2 crossing intervals"
        _assert_no_overlap(ivs)
        assert verify_schedule_ch3(res["schedule"], self.df, P) == []

    def test_fcfs_same_rules(self):
        fc = solve_fcfs_ch3(self.df, P)
        assert fc["status"] == "fcfs_ok"
        ivs = _25L_intervals(fc["schedule"], P)
        assert len(ivs) == 4
        _assert_no_overlap(ivs)
        assert verify_schedule_ch3(fc["schedule"], self.df, P) == []

    def test_zero_noise_des_reproduces_plan(self):
        res = solve_milp_ch3(self.df, P)
        des = run_des_ch3(res["schedule"], P)
        assert des.overlap_violations_25L() == []
        frame = des.to_frame().set_index("flight_id")
        s = res["schedule"].set_index("id")
        for fid in s.index:
            assert abs(frame.loc[fid, "actual_start"]
                       - s.loc[fid, "scheduled_time"]) < 1.0
        for fid in s[s["operation"] == "ARR"].index:
            assert abs(frame.loc[fid, "actual_crossing"]
                       - s.loc[fid, "crossing_time"]) < 1.0


# ── Test 4: full 50-flight instances (main VVTS + synthetic stress) ──────
# On the committed report datasets the solver MUST deliver a usable
# incumbent: no-solution / infeasible / missing schedule is a FAILURE.

@pytest.fixture(scope="module", params=["vvts", "synthetic_stress"])
def scenario_df(request):
    df = load_dataset(request.param)
    assert (df["operation"] == "ARR").sum() == N_ARR
    assert (df["operation"] == "DEP").sum() == N_DEP
    return request.param, df


@pytest.fixture(scope="module")
def scenario_milp(scenario_df):
    name, df = scenario_df
    return name, df, solve_milp_ch3(df, P)


class TestFull50:
    def test_model_size_matches_chapter3(self, scenario_milp):
        _, _, milp = scenario_milp
        # 148 continuous + 1849 binary = 1997 variables; 4324 constraints
        assert milp["n_variables"] == 1997, milp["n_variables"]
        assert milp["n_constraints"] == 4324, milp["n_constraints"]

    def test_solver_delivers_incumbent(self, scenario_milp):
        name, _, milp = scenario_milp
        assert milp["status"] in (SolveStatus.OPTIMAL.value,
                                  SolveStatus.FEASIBLE_TIMEOUT.value), \
            f"{name}: solver must deliver an incumbent, got {milp['status']}"
        assert milp["schedule"] is not None, f"{name}: no schedule returned"
        assert milp["objective"] is not None

    def test_verifier_empty_for_solution(self, scenario_milp):
        name, df, milp = scenario_milp
        assert milp["schedule"] is not None, f"{name}: no schedule returned"
        assert verify_schedule_ch3(milp["schedule"], df, P) == []

    def test_fcfs_feasible_and_clean(self, scenario_df):
        name, df = scenario_df
        fc = solve_fcfs_ch3(df, P)
        assert fc["status"] == "fcfs_ok", \
            f"{name}: FCFS infeasible: {fc['infeasible_reason']}"
        assert verify_schedule_ch3(fc["schedule"], df, P) == []

    def test_report_solver_diagnostics(self, scenario_milp):
        _, _, milp = scenario_milp
        info = milp["solver_info"]
        assert info["cbc_result_line"] is not None
        assert "mip_gap" in info


# ── Verifier hardening (bo kiem tra doc lap khong duoc "bo lot") ─────────

class TestVerifierCatchesTampering:
    df = _mk_df([
        {"id": "A1", "op": "ARR", "target": 0},
        {"id": "D1", "op": "DEP", "target": 100},
    ])

    @pytest.fixture(scope="class")
    def sched(self):
        res = solve_milp_ch3(self.df, P)
        assert res["status"] == SolveStatus.OPTIMAL.value
        return res["schedule"]

    def test_dropped_crossing_columns_is_a_violation(self, sched):
        broken = sched.drop(columns=["crossing_time", "crossing_wait"])
        v = verify_schedule_ch3(broken, self.df, P)
        assert any("missing required column" in s for s in v), v

    def test_inflated_delay_is_a_violation(self, sched):
        broken = sched.copy()
        broken["delay"] = broken["delay"] + 100.0
        v = verify_schedule_ch3(broken, self.df, P)
        assert any(s.startswith("R2:") for s in v), v


# ── Regression: R6 / d_max removed (model scope locked to R1–R5) ──────────
# GVHD: R6 was surveyed as a sensitivity constraint but never active in the
# base scenario; it is removed from the delivered build to match the R1–R5
# model scope. These tests fail if delay_cap / d_max / R6 is reintroduced,
# both as an accepted input and as a generated constraint.

class TestR6Removed:
    def test_params_reject_delay_cap(self):
        p = Chapter3Params()
        assert not hasattr(p, "delay_cap"), "Chapter3Params must not carry delay_cap"
        import chapter3.params as cp
        assert not hasattr(cp, "DELAY_CAP_LEVELS")
        with pytest.raises(TypeError):
            Chapter3Params(delay_cap=240)

    def test_adapter_make_params_rejects_delay_cap(self):
        from app import core_adapter as ca
        assert not hasattr(ca.make_params(), "delay_cap")
        with pytest.raises(TypeError):
            ca.make_params(delay_cap=240)

    def test_no_dmax_sweep_in_experiments(self):
        import chapter3.experiments as ex
        assert not hasattr(ex, "run_dmax_sweep")

    def test_base_model_size_is_r1_r5_only(self):
        # The base 50-flight MILP must still be exactly 1997 vars / 4324 rows
        # (R1–R5); a reintroduced R6 would add dmax_* rows and break this.
        df = load_dataset("vvts")
        milp = solve_milp_ch3(df, P)
        assert milp["n_variables"] == 1997, milp["n_variables"]
        assert milp["n_constraints"] == 4324, milp["n_constraints"]

    def test_source_free_of_r6_tokens(self):
        import re
        root = Path(__file__).resolve().parent.parent
        files = ["chapter3/milp.py", "chapter3/verify.py",
                 "chapter3/params.py", "chapter3/experiments.py",
                 "chapter3/run_experiments.py",
                 "app/core_adapter.py", "app/main_window.py"]
        pat = re.compile(r"delay_cap|d_max|dmax|r6", re.IGNORECASE)
        offenders = {}
        for rel in files:
            hits = [ln.strip() for ln in
                    (root / rel).read_text(encoding="utf-8").splitlines()
                    if pat.search(ln)]
            if hits:
                offenders[rel] = hits
        assert not offenders, offenders
