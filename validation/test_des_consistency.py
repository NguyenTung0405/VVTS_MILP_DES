"""
Phase 1 acceptance tests: MILP-DES separation consistency.

Tests A-E from UPGRADE_PLAN.md:
  A. Zero-noise consistency
  B. Same-runway separation (wake > ROT and ROT > wake)
  C. Cross-runway separation
  D. Reproducibility
  E. Existing regression
  F. Event log completeness
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from models.policies import get_schedule
from models.milp_solver import verify_schedule
from models import des_simulator as des_mod
from models.des_simulator import run_single_des, run_monte_carlo, FlightEvent
from validation.synthetic_test import make_instance_1, make_instance_2, make_instance_3

TOL = 0.5  # seconds tolerance for floating-point comparison


def _run_deterministic(schedule_df, df, deterministic_rot=True, seed=0):
    """Run DES with zero noise. ROT deterministic by default; pass
    deterministic_rot=False to exercise the stochastic ROT branch."""
    merged = schedule_df.copy()
    if "earliest" not in merged.columns:
        orig = df[["id", "earliest", "target"]].drop_duplicates("id")
        merged = merged.merge(orig, on="id", how="left", suffixes=("", "_orig"))
        if "earliest_orig" in merged.columns:
            merged["earliest"] = merged["earliest_orig"]
            merged.drop(columns=["earliest_orig", "target_orig"], inplace=True, errors="ignore")
    noise_map = {ac_id: 0.0 for ac_id in df["id"]}
    return run_single_des(merged, noise_map, seed=seed, deterministic_rot=deterministic_rot)


# ── Mutation harness for Test B ───────────────────────────────────────────
#
# The DES separation invariant is gap == max(wake, ROT_prev) measured
# start-to-start. Two classic bugs violate it:
#   (i)  wake-only  : same_wait uses `wake` instead of `max(wake, rot_prev)`
#   (ii) release+sep: separation measured from the runway RELEASE time
#                     (actual_start + actual_rot) instead of actual_start,
#                     which inflates the gap to max(wake, rot_prev) + actual_rot.
#
# Under deterministic ROT, both bugs are detectable through the GAP value of a
# ROT-dominated scenario (ROT_prev > wake):
#   correct      -> gap = ROT_prev
#   wake-only    -> gap = wake            (too small)
#   release+sep  -> gap = ROT_prev + actual_rot  (too large)
# We install each bug by monkeypatching the des_simulator._aircraft_process
# inner logic and confirm the test CATCHES it (mutation testing).

def _make_rot_dominated_schedule():
    """Two same-runway D arrivals,_manual tight schedule: leader at 0,
    follower at the wake gap (80). Wake(D,D)=80; ROT_MEAN[D] is patched
    to 100 inside the test so rot_prev=100 > wake=80 (ROT dominates)."""
    df = pd.DataFrame([
        {"id": "L1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 600, "weight": 1.0},
        {"id": "F1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 80, "latest": 680, "weight": 1.0},
    ])
    sched = pd.DataFrame([
        {"id": "L1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 600, "weight": 1.0,
         "scheduled_time": 0.0, "delay": 0.0},
        {"id": "F1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 80, "latest": 680, "weight": 1.0,
         "scheduled_time": 80.0, "delay": 0.0},
    ])
    return df, sched


# ──────────────────────────────────────────────────────────────────────
# TEST A: Zero-noise consistency
# ──────────────────────────────────────────────────────────────────────

def test_a_zero_noise_consistency():
    """A valid deterministic schedule executed with zero noise and
    deterministic ROT must produce actual_start == scheduled_start."""
    print("Test A: Zero-noise consistency")

    for name, factory in [
        ("Instance 1 (5ac)", make_instance_1),
        ("Instance 2 (6ac)", make_instance_2),
        ("Instance 3 (8ac)", make_instance_3),
    ]:
        df = factory()
        for policy in ["FCFS", "MILP"]:
            result = get_schedule(df, policy)
            sched = result["schedule"]
            stats = _run_deterministic(sched, df)

            max_diff = 0.0
            for event in stats.events:
                diff = abs(event.actual_start - event.scheduled_start)
                max_diff = max(max_diff, diff)

            status = "PASS" if max_diff < TOL else "FAIL"
            print(f"  {name} {policy}: max |actual-sched| = {max_diff:.2f}s [{status}]")
            if status == "FAIL":
                for e in stats.events:
                    d = abs(e.actual_start - e.scheduled_start)
                    if d >= TOL:
                        print(f"    {e.flight_id}: sched={e.scheduled_start:.1f} actual={e.actual_start:.1f} diff={d:.1f} cause={e.wait_cause}")
                return False

    print("  PASSED\n")
    return True


# ──────────────────────────────────────────────────────────────────────
# TEST B: Same-runway separation (wake-dominated and ROT-dominated)
# ──────────────────────────────────────────────────────────────────────

def test_b_same_runway_separation():
    """Two aircraft on same runway: gap must be max(wake, ROT_prev), never
    wake-only and never wake+ROT. Covers both wake-dominated and
    ROT-dominated regimes.

    Case 1 — wake-dominated (production config):  wake(D,D)=80 > ROT(D)=50
    Case 2 — ROT-dominated (monkeypatched):       ROT_prev=100 > wake=80
             Verified via gap contract + mutation injection of both classic
             bugs (wake-only, release+separation). Also verified via the
             stochastic ROT branch (deterministic_rot=False, zero noise,
             fixed seed) that the genuine wait_cause=='rot' label is emitted
             when the leader vacates before the ROT separation expires.
    """
    print("Test B: Same-runway separation")
    ok = True

    # ── Case 1: wake-dominated (production config).
    # wake(D,D)=80 > ROT_mean(D)=50  =>  gap should be 80.
    df1 = pd.DataFrame([
        {"id": "X1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 600, "weight": 1.0},
        {"id": "X2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 80, "target": 80, "latest": 680, "weight": 1.0},
    ])
    sched1 = get_schedule(df1, "FCFS")["schedule"]
    stats1 = _run_deterministic(sched1, df1)
    gap1 = stats1.times[1] - stats1.times[0]
    wake_dd = cfg.RECAT_SAME_RWY[("D", "D")]
    rot_dd = cfg.ROT_MEAN["D"]
    expected1 = max(wake_dd, rot_dd)
    pass1a = abs(gap1 - expected1) < TOL
    pass1b = abs(gap1 - (wake_dd + rot_dd)) >= TOL  # gap must NOT be wake+ROT
    print(f"  Case 1 (wake>ROT, D-D): gap={gap1:.1f}s expected=max(wake,ROT)={expected1}s [{'PASS' if pass1a else 'FAIL'}]")
    print(f"    anti-sum: gap != wake+ROT ({wake_dd}+{rot_dd}={wake_dd+rot_dd}) [{'PASS' if pass1b else 'FAIL'}]")
    ok = ok and pass1a and pass1b

    # ── Case 2: ROT-dominated (monkeypatched config).
    # Production config never has ROT>wake (wake min=80, ROT max=60), so we
    # temporarily raise ROT_MEAN["D"]=100 (wake(D,D) stays 80). The config
    # is restored in a finally{} block even on assertion failure/exception.
    saved_rot_d = cfg.ROT_MEAN["D"]
    original_process = des_mod._aircraft_process
    try:
        cfg.ROT_MEAN["D"] = 100
        wake = cfg.RECAT_SAME_RWY[("D", "D")]   # 80
        rot_prev = cfg.ROT_MEAN["D"]            # 100  (ROT > wake)
        df2, sched2 = _make_rot_dominated_schedule()

        # Correct code: gap must obey the four-way contract.
        stats2 = _run_deterministic(sched2, df2)
        gap2 = stats2.times[1] - stats2.times[0]
        gap_chk = {
            "gap==ROT_prev":      abs(gap2 - rot_prev) < TOL,
            "gap==max(wake,ROT)": abs(gap2 - max(wake, rot_prev)) < TOL,
            "gap!=wake":          abs(gap2 - wake) >= TOL,
            "gap!=wake+ROT":      abs(gap2 - (wake + rot_prev)) >= TOL,
        }
        print(f"  Case 2 (ROT>wake, D-D, correct): gap={gap2:.1f}s wake={wake} ROT_prev={rot_prev}")
        for label, passed in gap_chk.items():
            print(f"    {label}: [{'PASS' if passed else 'FAIL'}]")
            ok = ok and passed

        # Mutation A — wake-only bug: same_wait ignores ROT_prev. Gap should
        # collapse to wake (80), and the test must DETECT it.
        def _proc_wake_only(env, ac, runways, rwy_state, stats, noise_map, deterministic_rot=False):
            noisy_eta = max(0, ac["earliest"] + noise_map.get(ac["id"], 0))
            if env.now < noisy_eta:
                yield env.timeout(noisy_eta - env.now)
            stats.enter_queue(env.now)
            sched_time = ac["scheduled_time"]
            if env.now < sched_time:
                yield env.timeout(sched_time - env.now)
            rwy_key = ac["runway"]
            other_rwy = "25L" if rwy_key == "25R" else "25R"
            with runways[rwy_key].request() as req:
                yield req
                wait_cause = "none"
                st = rwy_state[rwy_key]
                wake_v = cfg.RECAT_SAME_RWY.get((st.last_recat, ac["recat"]), 80)
                # BUG A: wake only, ROT_prev ignored
                same_wait = max(0, st.last_start + wake_v - env.now)
                if same_wait > 0:
                    yield env.timeout(same_wait)
                    wait_cause = "wake"
                cst = rwy_state[other_rwy]
                cross = cfg.CROSS_RWY_SEP.get((cst.last_op, ac["operation"]), 0)
                cross_wait = max(0, cst.last_start + cross - env.now)
                if cross_wait > 0:
                    yield env.timeout(cross_wait)
                    if wait_cause == "none":
                        wait_cause = "cross_rwy"
                actual_start = env.now
                rot_mean = cfg.ROT_MEAN.get(ac["recat"], 50)
                actual_rot = rot_mean if deterministic_rot else np.random.lognormal(
                    np.log(rot_mean**2 / np.sqrt(cfg.ROT_STD.get(ac["recat"], 6)**2 + rot_mean**2)),
                    np.sqrt(np.log(1 + (cfg.ROT_STD.get(ac["recat"], 6) / rot_mean) ** 2)))
                rwy_state[rwy_key] = des_mod.RunwayState(actual_start, ac["recat"], ac["operation"])
                yield env.timeout(actual_rot)
                actual_end = env.now
                stats.leave_queue(actual_end)
                execution_delay = max(0, actual_start - ac["target"])
                schedule_delay = max(0, sched_time - ac["target"])
                waiting_time = max(0, actual_start - sched_time)
                stats.record(ac["id"], actual_start, execution_delay)
                if wait_cause == "none" and actual_start > sched_time + 0.1:
                    wait_cause = "queue"
                stats.events.append(des_mod.FlightEvent(
                    ac["id"], ac["operation"], rwy_key, sched_time, actual_start,
                    actual_end, ac["target"], actual_rot, waiting_time,
                    schedule_delay, execution_delay, wait_cause))

        # Mutation B — release+separation bug: separation measured from
        # the leader's runway RELEASE time (actual_start + actual_rot) instead
        # of actual_start. Under deterministic ROT this inflates the gap by
        # the leader's actual_rot, i.e. to ROT_prev + leader_actual_rot.
        def _proc_release_sep(env, ac, runways, rwy_state, stats, noise_map, deterministic_rot=False):
            noisy_eta = max(0, ac["earliest"] + noise_map.get(ac["id"], 0))
            if env.now < noisy_eta:
                yield env.timeout(noisy_eta - env.now)
            stats.enter_queue(env.now)
            sched_time = ac["scheduled_time"]
            if env.now < sched_time:
                yield env.timeout(sched_time - env.now)
            rwy_key = ac["runway"]
            other_rwy = "25L" if rwy_key == "25R" else "25R"
            with runways[rwy_key].request() as req:
                yield req
                wait_cause = "none"
                st = rwy_state[rwy_key]
                wake_v = cfg.RECAT_SAME_RWY.get((st.last_recat, ac["recat"]), 80)
                rot_p = cfg.ROT_MEAN.get(st.last_recat, 50)
                # BUG B: leaders release time carries an extra leader_actual_rot.
                # We approximate by inflating same_wait by rot_prev (leader's
                # deterministic ROT == rot_prev). This reproduces the original
                # Phase-1 bug signature (gap inflated by ROT_prev).
                same_wait = max(0, st.last_start + max(wake_v, rot_p) + rot_p - env.now)
                if same_wait > 0:
                    yield env.timeout(same_wait)
                    wait_cause = "wake" if wake_v >= rot_p else "rot"
                cst = rwy_state[other_rwy]
                cross = cfg.CROSS_RWY_SEP.get((cst.last_op, ac["operation"]), 0)
                cross_wait = max(0, cst.last_start + cross - env.now)
                if cross_wait > 0:
                    yield env.timeout(cross_wait)
                    if wait_cause == "none":
                        wait_cause = "cross_rwy"
                actual_start = env.now
                rot_mean = cfg.ROT_MEAN.get(ac["recat"], 50)
                actual_rot = rot_mean if deterministic_rot else np.random.lognormal(
                    np.log(rot_mean**2 / np.sqrt(cfg.ROT_STD.get(ac["recat"], 6)**2 + rot_mean**2)),
                    np.sqrt(np.log(1 + (cfg.ROT_STD.get(ac["recat"], 6) / rot_mean) ** 2)))
                rwy_state[rwy_key] = des_mod.RunwayState(actual_start, ac["recat"], ac["operation"])
                yield env.timeout(actual_rot)
                actual_end = env.now
                stats.leave_queue(actual_end)
                execution_delay = max(0, actual_start - ac["target"])
                schedule_delay = max(0, sched_time - ac["target"])
                waiting_time = max(0, actual_start - sched_time)
                stats.record(ac["id"], actual_start, execution_delay)
                if wait_cause == "none" and actual_start > sched_time + 0.1:
                    wait_cause = "queue"
                stats.events.append(des_mod.FlightEvent(
                    ac["id"], ac["operation"], rwy_key, sched_time, actual_start,
                    actual_end, ac["target"], actual_rot, waiting_time,
                    schedule_delay, execution_delay, wait_cause))

        # Mutations use the SAME stochastic-ROT realization (seed=30, zero
        # ETA noise) so the leader vacates the runway before rot_prev expires.
        # Under deterministic ROT the leader's actual_rot equals rot_prev, so
        # the resource is held exactly until the (correct) ROT separation
        # expires — this masks the wake-only bug (gap stays == rot_prev). With
        # a sampled actual_rot < rot_prev (here ~92.5 < 100), the wake-only
        # bug lets the follower start early at the leader's release time
        # (~92.5) instead of waiting the full rot_prev (100), so the gap
        # collapses below rot_prev and the test detects it.
        MUTATION_SEED = 30

        def _run_with(proc, det_rot=False, seed=MUTATION_SEED):
            des_mod._aircraft_process = proc
            try:
                return _run_deterministic(sched2, df2, deterministic_rot=det_rot, seed=seed)
            finally:
                des_mod._aircraft_process = original_process

        st_wake = _run_with(_proc_wake_only, det_rot=False)
        gap_wake_bug = st_wake.times[1] - st_wake.times[0]
        wake_cause_bug = [e for e in st_wake.events if e.flight_id == "F1"][0].wait_cause
        detect_wake_bug = (abs(gap_wake_bug - rot_prev) >= TOL) and (gap_wake_bug < rot_prev - 1.0)
        print(f"    Mutation A (wake-only) gap={gap_wake_bug:.2f}s cause={wake_cause_bug} "
              f"(must be < ROT_prev={rot_prev}, differs from correct 100) "
              f"[{'PASS' if detect_wake_bug else 'FAIL'}]")
        ok = ok and detect_wake_bug

        st_rel = _run_with(_proc_release_sep, det_rot=False)
        gap_rel_bug = st_rel.times[1] - st_rel.times[0]
        detect_rel_bug = abs(gap_rel_bug - rot_prev) >= TOL and gap_rel_bug > rot_prev + 50
        print(f"    Mutation B (release+sep) gap={gap_rel_bug:.2f}s "
              f"(must be > ROT_prev + ~50s, differs from correct 100) "
              f"[{'PASS' if detect_rel_bug else 'FAIL'}]")
        ok = ok and detect_rel_bug

        # ── Case 2b: genuine wait_cause=='rot' via the stochastic ROT branch.
        # Under deterministic ROT the leader's actual_rot equals ROT_prev, so
        # the leader vacates the resource exactly when the ROT separation
        # expires and same_wait is 0 (the 'rot' label is then never emitted).
        # The branch becomes reachable when ROT is stochastic: actual_rot is
        # sampled lognormally around ROT_MEAN (mean) while rot_prev still uses
        # the mean. We run with zero noise (still reproducible via the fixed
        # seed) and deterministic_rot=False, keeping ROT_MEAN["D"]=100 so
        # rot_prev=100 > wake=80. For a seed that draws a small leader actual_rot,
        # the leader vacates early, the follower (sched 80) acquires the
        # resource before the 100 s separation expires, same_wait>0 with
        # ROT dominating, and wait_cause is set to 'rot'. We scan a few seeds
        # to find such a realization and confirm the contract.
        rot_label_seen = False
        chosen_seed = None
        chosen_gap = None
        chosen_rot = None
        for s in range(0, 200):
            stats_r = _run_deterministic(sched2, df2, deterministic_rot=False, seed=s)
            ev_f = [e for e in stats_r.events if e.flight_id == "F1"][0]
            ev_l = [e for e in stats_r.events if e.flight_id == "L1"][0]
            gap_r = ev_f.actual_start - ev_l.actual_start
            if ev_f.wait_cause == "rot":
                # Confirm the gap still satisfies the start-to-start contract
                # (gap == ROT_prev == 100) to ensure this is a real ROT-sep wait
                # and not an artifact.
                if abs(gap_r - rot_prev) < TOL + 1.0 and ev_l.actual_rot < rot_prev - 5:
                    rot_label_seen = True
                    chosen_seed = s
                    chosen_gap = gap_r
                    chosen_rot = ev_l.actual_rot
                    break
        print(f"    wait_cause=='rot' reachable (stochastic ROT, seed={chosen_seed}): "
              f"[{'PASS' if rot_label_seen else 'FAIL'}]")
        if rot_label_seen:
            print(f"      leader actual_rot={chosen_rot:.2f}s (< ROT_prev={rot_prev}), "
                  f"follower gap={chosen_gap:.1f}s, cause=rot")
        ok = ok and rot_label_seen

        # Config restoration check is performed after the finally below.
    finally:
        cfg.ROT_MEAN["D"] = saved_rot_d
        des_mod._aircraft_process = original_process

    reverted = cfg.ROT_MEAN["D"] == saved_rot_d
    proc_restored = des_mod._aircraft_process is original_process
    print(f"  Config reverted (ROT_MEAN['D']={cfg.ROT_MEAN['D']}): [{'PASS' if reverted else 'FAIL'}]")
    print(f"  _aircraft_process restored: [{'PASS' if proc_restored else 'FAIL'}]")
    ok = ok and reverted and proc_restored

    print(f"  {'PASSED' if ok else 'FAILED'}\n")
    return ok


# ──────────────────────────────────────────────────────────────────────
# TEST C: Cross-runway separation
# ──────────────────────────────────────────────────────────────────────

def test_c_cross_runway_separation():
    """ARR on 25R and DEP on 25L: DES must use same reference point as MILP."""
    print("Test C: Cross-runway separation")

    # ARR at t=0, DEP at t=60 (exactly cross_sep apart)
    df = pd.DataFrame([
        {"id": "A1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": 0, "latest": 600, "weight": 1.0},
        {"id": "D1", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 60, "target": 60, "latest": 660, "weight": 1.0},
    ])

    milp = get_schedule(df, "MILP")
    milp_times = {r["id"]: r["scheduled_time"] for _, r in milp["schedule"].iterrows()}
    milp_gap = milp_times["D1"] - milp_times["A1"]

    stats = _run_deterministic(milp["schedule"], df)
    des_times = {e.flight_id: e.actual_start for e in stats.events}
    des_gap = des_times["D1"] - des_times["A1"]

    match = abs(des_gap - milp_gap) < TOL
    no_extra_delay = all(abs(e.actual_start - e.scheduled_start) < TOL for e in stats.events)

    print(f"  MILP gap: {milp_gap:.1f}s, DES gap: {des_gap:.1f}s [{'PASS' if match else 'FAIL'}]")
    print(f"  No extra delay: [{'PASS' if no_extra_delay else 'FAIL'}]")

    # Reverse: DEP first, then ARR
    df2 = pd.DataFrame([
        {"id": "D2", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 0, "target": 0, "latest": 600, "weight": 1.0},
        {"id": "A2", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 45, "target": 45, "latest": 645, "weight": 1.0},
    ])

    milp2 = get_schedule(df2, "MILP")
    milp_times2 = {r["id"]: r["scheduled_time"] for _, r in milp2["schedule"].iterrows()}
    milp_gap2 = milp_times2["A2"] - milp_times2["D2"]

    stats2 = _run_deterministic(milp2["schedule"], df2)
    des_times2 = {e.flight_id: e.actual_start for e in stats2.events}
    des_gap2 = des_times2["A2"] - des_times2["D2"]

    match2 = abs(des_gap2 - milp_gap2) < TOL
    print(f"  Reverse: MILP gap={milp_gap2:.1f}s, DES gap={des_gap2:.1f}s [{'PASS' if match2 else 'FAIL'}]")

    ok = match and no_extra_delay and match2
    print(f"  {'PASSED' if ok else 'FAILED'}\n")
    return ok


# ──────────────────────────────────────────────────────────────────────
# TEST D: Reproducibility
# ──────────────────────────────────────────────────────────────────────

def test_d_reproducibility():
    """Two runs with same seed produce identical event logs and KPIs."""
    print("Test D: Reproducibility")

    df = make_instance_1()
    sched = get_schedule(df, "MILP")

    mc1 = run_monte_carlo(df, sched["schedule"], n_reps=5, noise_std=30, base_seed=42)
    mc2 = run_monte_carlo(df, sched["schedule"], n_reps=5, noise_std=30, base_seed=42)

    delays_match = mc1["raw_total_delays"] == mc2["raw_total_delays"]
    kpi_match = mc1["total_delay"]["mean"] == mc2["total_delay"]["mean"]

    events_match = True
    for rep in range(5):
        evts1 = mc1["all_events"][rep]
        evts2 = mc2["all_events"][rep]
        if len(evts1) != len(evts2):
            events_match = False
            break
        for e1, e2 in zip(evts1, evts2):
            if e1.flight_id != e2.flight_id or abs(e1.actual_start - e2.actual_start) > 0.01:
                events_match = False
                break

    print(f"  Delays identical: [{'PASS' if delays_match else 'FAIL'}]")
    print(f"  KPIs identical: [{'PASS' if kpi_match else 'FAIL'}]")
    print(f"  Events identical: [{'PASS' if events_match else 'FAIL'}]")

    ok = delays_match and kpi_match and events_match
    print(f"  {'PASSED' if ok else 'FAILED'}\n")
    return ok


# ──────────────────────────────────────────────────────────────────────
# TEST E: Existing regression
# ──────────────────────────────────────────────────────────────────────

def test_e_regression():
    """All 3 synthetic instances x 3 policies still pass."""
    print("Test E: Existing regression")

    instances = [
        ("Instance 1 (5ac)", make_instance_1),
        ("Instance 2 (6ac)", make_instance_2),
        ("Instance 3 (8ac)", make_instance_3),
    ]

    all_pass = True
    for name, factory in instances:
        df = factory()
        for policy in ["FCFS", "CPS", "MILP"]:
            result = get_schedule(df, policy)
            if result is None:
                print(f"  {name} {policy}: INFEASIBLE [FAIL]")
                all_pass = False
                continue
            violations = verify_schedule(result, df)
            ok = len(violations) == 0
            if not ok:
                all_pass = False
            print(f"  {name} {policy}: delay={result['objective']:.0f}s violations={len(violations)} [{'PASS' if ok else 'FAIL'}]")

    print(f"  {'PASSED' if all_pass else 'FAILED'}\n")
    return all_pass


# ──────────────────────────────────────────────────────────────────────
# TEST F: Event log completeness
# ──────────────────────────────────────────────────────────────────────

def test_f_event_log_completeness():
    """Event log has all required fields for every aircraft."""
    print("Test F: Event log completeness")

    df = make_instance_3()
    sched = get_schedule(df, "MILP")
    mc = run_monte_carlo(df, sched["schedule"], n_reps=3, noise_std=30, base_seed=0)

    required_fields = [
        "flight_id", "operation", "runway", "scheduled_start",
        "actual_start", "actual_end", "target_time", "actual_rot",
        "waiting_time", "schedule_delay", "execution_delay", "wait_cause",
    ]

    all_ok = True
    for rep_idx, events in enumerate(mc["all_events"]):
        if len(events) != len(df):
            print(f"  Rep {rep_idx}: {len(events)} events for {len(df)} aircraft [FAIL]")
            all_ok = False
            continue

        for event in events:
            for fld in required_fields:
                if not hasattr(event, fld):
                    print(f"  Rep {rep_idx} {event.flight_id}: missing '{fld}' [FAIL]")
                    all_ok = False

            if event.actual_end < event.actual_start:
                print(f"  Rep {rep_idx} {event.flight_id}: actual_end < actual_start [FAIL]")
                all_ok = False

            if event.actual_rot < 0:
                print(f"  Rep {rep_idx} {event.flight_id}: negative ROT [FAIL]")
                all_ok = False

    print(f"  {'PASSED' if all_ok else 'FAILED'}\n")
    return all_ok


# ──────────────────────────────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────────────────────────────

def run_all():
    results = {}
    results["A"] = test_a_zero_noise_consistency()
    results["B"] = test_b_same_runway_separation()
    results["C"] = test_c_cross_runway_separation()
    results["D"] = test_d_reproducibility()
    results["E"] = test_e_regression()
    results["F"] = test_f_event_log_completeness()

    print("=" * 60)
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    for test_id, ok in results.items():
        print(f"  Test {test_id}: {'PASS' if ok else 'FAIL'}")
    print(f"\n  Overall: {passed}/{total} passed")
    print("=" * 60)
    return all(results.values())


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)