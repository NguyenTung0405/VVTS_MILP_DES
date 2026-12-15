"""
Phase 2B tests (repair pass): 21 test groups, all assert-based.
"""

from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pulp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from models.milp_solver import (
    SolverStatus,
    _classify_solver_status,
    solve_milp,
    verify_rolling_schedule,
)
from models.policies import get_schedule
from models.rolling_horizon import run_rolling_horizon
from models.state_models import (
    FlightStatus, RunwayBoundary, BoundaryState, EpochState,
    _FrozenDict, _deep_freeze, _np_to_py, _json_safe,
    classify_to_boundary, validate_epoch_state,
)
from data.generate_synthetic import generate_aircraft_data


def _small():
    return pd.DataFrame([
        {"id":"A1","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":600,"weight":1.0},
        {"id":"A2","recat":"D","operation":"ARR","runway":"25R","earliest":50,"target":80,"latest":680,"weight":1.0},
        {"id":"D1","recat":"D","operation":"DEP","runway":"25L","earliest":0,"target":20,"latest":620,"weight":1.0},
        {"id":"D2","recat":"D","operation":"DEP","runway":"25L","earliest":60,"target":90,"latest":690,"weight":1.0},
        {"id":"A3","recat":"E","operation":"ARR","runway":"25R","earliest":130,"target":160,"latest":760,"weight":1.0},
    ])

def _rb25r(start=0.0, release=50.0, recat="D", op="ARR"):
    return BoundaryState(current_time=0, runway_boundaries={
        "25R": RunwayBoundary(runway="25R", last_flight_id="P",
            last_operation_type=op, last_recat=recat,
            last_actual_start=start, runway_release_time=release),
        "25L": RunwayBoundary.empty("25L")})


# 1. np.str_ normalization
def test_01_np_str_normalize():
    print("Test 01: np.str_ normalization")
    assert _np_to_py(np.str_("D")) == "D" and type(_np_to_py(np.str_("D"))) == str
    assert _np_to_py(np.str_("ARR")) == "ARR"
    frozen = _deep_freeze({"id":"A","recat":np.str_("D"),"op":np.str_("ARR"),"t":np.int64(100)})
    assert frozen["recat"] == "D" and type(frozen["recat"]) == str
    assert frozen["op"] == "ARR" and type(frozen["op"]) == str
    assert _json_safe(np.str_("D")) == "D" and type(_json_safe(np.str_("D"))) == str
    # Rolling with np.str_ data
    df = generate_aircraft_data(n=10, seed=1)
    res = run_rolling_horizon(df, "MILP", freeze_horizon=300, lookahead_horizon=900, rolling_step=300)
    assert "FAILED" not in res["status"], f"np.str_ crash: {res['status']}"
    assert set(res["schedule"]["id"]) == set(df["id"])
    print("  PASS")

# 2. Rolling MILP
def test_02_rolling_milp():
    print("Test 02: Rolling MILP")
    df = generate_aircraft_data(n=20, seed=42)
    res = run_rolling_horizon(df, "MILP", freeze_horizon=300, lookahead_horizon=900, rolling_step=300)
    assert "FAILED" not in res["status"], f"{res['status']}: {res.get('error','')}"
    assert res["violations"] == [], f"Violations: {res['violations']}"
    assert set(res["schedule"]["id"]) == set(df["id"])
    assert res["n_epochs"] >= 2
    print("  PASS")

# 3. Rolling FCFS
def test_03_rolling_fcfs():
    print("Test 03: Rolling FCFS")
    df = _small()
    res = run_rolling_horizon(df, "FCFS", freeze_horizon=500, lookahead_horizon=1000, rolling_step=500)
    assert "FAILED" not in res["status"], f"{res['status']}: {res.get('error','')}"
    assert res["violations"] == [], f"Violations: {res['violations']}"
    assert set(res["schedule"]["id"]) == set(df["id"])
    print("  PASS")

# 4. Rolling CPS
def test_04_rolling_cps():
    print("Test 04: Rolling CPS")
    df = generate_aircraft_data(n=20, seed=42)
    res = run_rolling_horizon(df, "CPS", freeze_horizon=300, lookahead_horizon=900, rolling_step=300)
    assert "FAILED" not in res["status"], f"{res['status']}: {res.get('error','')}"
    assert res["violations"] == [], f"Violations: {res['violations']}"
    assert set(res["schedule"]["id"]) == set(df["id"])
    print("  PASS")

# 5. Post-freeze EpochState correctness
def test_05_post_freeze_epoch():
    print("Test 05: Post-freeze EpochState")
    df = generate_aircraft_data(n=20, seed=42)
    res = run_rolling_horizon(df, "MILP", freeze_horizon=300, lookahead_horizon=900, rolling_step=300)
    assert "FAILED" not in res["status"]
    ep0 = res["epochs"][0]
    # Epoch 0 must have at least one COMMITTED flight (from post-freeze).
    assert len(ep0.flights_of(FlightStatus.COMMITTED)) >= 1, \
        f"Epoch 0 has no COMMITTED flights: {dict(ep0.flights_by_status)}"
    # boundary committed set must match flights_by_status COMMITTED.
    assert ep0.boundary_state.committed_flight_ids == frozenset(ep0.flights_of(FlightStatus.COMMITTED))
    # epoch log n_committed must match.
    log0 = res["epoch_log"].iloc[0]
    assert int(log0["n_committed"]) == len(ep0.flights_of(FlightStatus.COMMITTED)), \
        f"epoch_log n_committed {log0['n_committed']} != partition {len(ep0.flights_of(FlightStatus.COMMITTED))}"
    print("  PASS")

# 6. Commitment across 3+ epochs (no conditional skip)
def test_06_commitment_persistence():
    print("Test 06: Commitment persistence across epochs")
    df = generate_aircraft_data(n=20, seed=42)
    res = run_rolling_horizon(df, "MILP", freeze_horizon=300, lookahead_horizon=900, rolling_step=300)
    assert "FAILED" not in res["status"]
    epochs = res["epochs"]
    assert len(epochs) >= 3, f"Need >=3 epochs, got {len(epochs)}"
    # Find a flight committed in epoch 0.
    ep0_comm = set(epochs[0].flights_of(FlightStatus.COMMITTED))
    assert len(ep0_comm) >= 1, "Epoch 0 has no committed flights"
    fid = sorted(ep0_comm)[0]
    # Check it stays COMMITTED with the same scheduled_time across all epochs
    # where it appears in the partition. NO conditional skip.
    times = []
    for ep in epochs:
        if fid in ep.flights_of(FlightStatus.COMMITTED):
            for rec in ep.boundary_state.pending_schedule_records:
                if rec.get("id") == fid:
                    times.append(float(rec["scheduled_time"]))
                    break
    assert len(times) >= 2, f"Flight {fid} not found in enough epochs: {len(times)}"
    assert all(t == times[0] for t in times), \
        f"Committed flight {fid} changed time: {times}"
    print("  PASS")

# 7. Metadata mismatch rejected
def test_07_metadata_mismatch():
    print("Test 07: Metadata mismatch")
    df = _small()
    fixed = pd.DataFrame([{"id":"A1","scheduled_time":0.0,"recat":"E"}])  # recat E != D
    raised = False
    try:
        solve_milp(df, fixed_schedule=fixed)
    except ValueError as e:
        if "recat mismatch" in str(e):
            raised = True
    assert raised, "Metadata mismatch not detected"
    print("  PASS")

# 8. Boundary committed ID missing fixed record
def test_08_boundary_committed_missing_fixed():
    print("Test 08: Boundary committed ID missing fixed record")
    df = _small()
    sched = pd.DataFrame([
        {"id":"A1","scheduled_time":0.0,"recat":"D","operation":"ARR","runway":"25R","target":0,"delay":0.0},
    ])
    boundary = BoundaryState(
        current_time=0, epoch_index=0,
        executed_flight_ids=frozenset(),
        committed_flight_ids=frozenset({"A1", "A2"}),  # A2 missing from schedule
        pending_schedule_records=tuple(),
    )
    raised = False
    try:
        run_rolling_horizon(df, "MILP", epoch_start=0,
            freeze_horizon=300, lookahead_horizon=900, rolling_step=300,
            initial_boundary=boundary, initial_schedule=sched)
    except ValueError as e:
        if "A2" in str(e):
            raised = True
    assert raised, "Boundary committed ID missing from schedule not detected"
    print("  PASS")

# 9. Duplicate input rejected (MILP, FCFS, CPS)
def test_09_duplicate_input():
    print("Test 09: Duplicate input (all three policies)")
    df = pd.concat([_small(), _small()[_small().id == "A1"]], ignore_index=True)
    for pol in ["MILP", "FCFS", "CPS"]:
        raised = False
        try:
            run_rolling_horizon(df, pol, freeze_horizon=500, lookahead_horizon=1000, rolling_step=500)
        except ValueError as e:
            if "duplicate" in str(e).lower():
                raised = True
        assert raised, f"Duplicate input ID not rejected for {pol}"
    print("  PASS")

# 10. Duplicate initial schedule
def test_10_dup_initial_schedule():
    print("Test 10: Duplicate initial schedule")
    df = _small()
    sched = pd.concat([
        pd.DataFrame([{"id":"A1","scheduled_time":0.0}]),
        pd.DataFrame([{"id":"A1","scheduled_time":10.0}]),
    ], ignore_index=True)
    raised = False
    try:
        run_rolling_horizon(df, "MILP", epoch_start=0,
            freeze_horizon=300, lookahead_horizon=900, rolling_step=300,
            initial_schedule=sched)
    except ValueError as e:
        if "duplicate" in str(e).lower():
            raised = True
    assert raised, "Duplicate initial schedule not detected"
    print("  PASS")

# 11. Unknown initial schedule
def test_11_unknown_initial_schedule():
    print("Test 11: Unknown initial schedule")
    df = _small()
    sched = pd.DataFrame([{"id":"GHOST","scheduled_time":0.0}])
    raised = False
    try:
        run_rolling_horizon(df, "MILP", epoch_start=0,
            freeze_horizon=300, lookahead_horizon=900, rolling_step=300,
            initial_schedule=sched)
    except ValueError as e:
        if "GHOST" in str(e) and ("unknown" in str(e).lower() or "not in input" in str(e).lower()):
            raised = True
    assert raised, "Unknown initial schedule ID not detected"
    print("  PASS")

# 12. Final violations cause failure
def test_12_final_violations_fail():
    print("Test 12: Final violations cause failure status")
    # Create a scenario where MILP is infeasible.
    df = pd.DataFrame([
        {"id":"X1","recat":"A","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":50,"weight":1.0},
        {"id":"X2","recat":"A","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":50,"weight":1.0},
    ])
    res = run_rolling_horizon(df, "MILP", freeze_horizon=100, lookahead_horizon=200, rolling_step=100)
    assert res["status"].startswith("FAILED"), f"Expected FAILED, got {res['status']}"
    assert len(res["violations"]) > 0, "Expected violations"
    print("  PASS")

# 13. Fixed-anchor order in FCFS/CPS
def test_13_fixed_anchor_order():
    print("Test 13: Fixed-anchor order FCFS/CPS")
    df = pd.DataFrame([
        {"id":"FLEX","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":600,"weight":1.0},
        {"id":"FIX","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":100,"latest":600,"weight":1.0},
    ])
    fixed = pd.DataFrame([{"id":"FIX","scheduled_time":0.0}])
    # FCFS
    res = solve_fcfs = get_schedule(df, "FCFS", fixed_schedule=fixed)
    if res is not None:
        sched = res["schedule"].sort_values("scheduled_time")
        fix_t = float(sched[sched.id=="FIX"]["scheduled_time"].iloc[0])
        flex_t = float(sched[sched.id=="FLEX"]["scheduled_time"].iloc[0])
        assert fix_t == 0.0, f"FIX changed: {fix_t}"
        assert flex_t >= fix_t + max(cfg.RECAT_SAME_RWY[("D","D")], cfg.ROT_MEAN["D"]), \
            f"FLEX {flex_t} too close to FIX {fix_t}"
    # MILP
    res2 = solve_milp(df, fixed_schedule=fixed)  # warm_start=True (default)
    if res2 is not None:
        sched2 = res2["schedule"].sort_values("scheduled_time")
        fix_t2 = float(sched2[sched2.id=="FIX"]["scheduled_time"].iloc[0])
        flex_t2 = float(sched2[sched2.id=="FLEX"]["scheduled_time"].iloc[0])
        assert fix_t2 == 0.0
        assert flex_t2 >= fix_t2 + 80 - 0.5
    print("  PASS")

# 14. Sparse temporal gap
def test_14_sparse_gap():
    print("Test 14: Sparse temporal gap")
    df = pd.DataFrame([
        {"id":"F1","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":600,"weight":1.0},
        {"id":"F2","recat":"D","operation":"ARR","runway":"25R","earliest":99000,"target":100000,"latest":100600,"weight":1.0},
    ])
    res = run_rolling_horizon(df, "MILP", freeze_horizon=300, lookahead_horizon=900, rolling_step=300)
    assert "FAILED" not in res["status"], f"Sparse failed: {res['status']}: {res.get('error','')}"
    assert set(res["schedule"]["id"]) == set(df["id"]), "ID coverage"
    assert res["violations"] == [], f"Violations: {res['violations']}"
    print("  PASS")

# 15. Fallback actually triggered
def test_15_fallback_triggered():
    print("Test 15: Fallback actually triggered")
    df = _small()
    res = run_rolling_horizon(df, "NONEXISTENT", freeze_horizon=500,
        lookahead_horizon=1000, rolling_step=500, fallback_policy="MILP")
    elog = res["epoch_log"]
    if len(elog) > 0:
        fb_flags = elog["fallback"].tolist() if "fallback" in elog.columns else []
        assert any(fb_flags), f"Fallback not triggered: {fb_flags}"
    assert "FAILED" not in res["status"], f"Fallback failed: {res['status']}"
    assert res["violations"] == [], f"Violations: {res['violations']}"
    # Top-level status must reflect the effective (fallback) policy, not the failed primary.
    assert "NONEXISTENT" not in res["status"].split("(")[0], \
        f"Top-level status shows failed primary policy: {res['status']}"
    assert "MILP" in res["status"], \
        f"Top-level status missing fallback policy: {res['status']}"
    assert "fallback" in res["status"].lower(), \
        f"Top-level status missing fallback marker: {res['status']}"
    print("  PASS")

# 16. Primary exception diagnostics
def test_16_primary_exception_diagnostics():
    print("Test 16: Primary exception diagnostics")
    df = _small()
    # Non-existent policy with no fallback → should fail with diagnostics.
    res = run_rolling_horizon(df, "NONEXISTENT", freeze_horizon=500,
        lookahead_horizon=1000, rolling_step=500)
    assert res["status"].startswith("FAILED"), f"Expected FAILED: {res['status']}"
    # The error should mention the exception type (ValueError for unknown policy).
    assert "ValueError" in res["status"] or "NONEXISTENT" in res["status"], \
        f"Error missing diagnostics: {res['status']}"
    print("  PASS")

# 17. Same-runway boundary
def test_17_same_runway_boundary():
    print("Test 17: Same-runway actual boundary")
    df = pd.DataFrame([
        {"id":"F1","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":600,"weight":1.0},
    ])
    b = _rb25r(start=100.0, release=150.0)
    res = solve_milp(df, boundary=b)
    assert res is not None
    t = float(res["schedule"]["scheduled_time"].iloc[0])
    expected = 100.0 + max(cfg.RECAT_SAME_RWY[("D","D")], cfg.ROT_MEAN["D"])
    assert t >= expected - 0.5, f"F1={t} < {expected}"
    print("  PASS")

# 18. Release time not separation origin
def test_18_release_not_sep():
    print("Test 18: Release time not separation origin")
    df = pd.DataFrame([
        {"id":"F1","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":600,"weight":1.0},
    ])
    b1 = _rb25r(start=100.0, release=150.0)
    b2 = _rb25r(start=100.0, release=999.0)
    r1 = solve_milp(df, boundary=b1)
    r2 = solve_milp(df, boundary=b2)
    t1 = float(r1["schedule"]["scheduled_time"].iloc[0])
    t2 = float(r2["schedule"]["scheduled_time"].iloc[0])
    assert t1 == t2, f"Release changed separation: {t1} vs {t2}"
    print("  PASS")

# 19. Dense 30-flight rolling (time_limit=3 per epoch)
def test_19_dense_30():
    print("Test 19: Dense 30-flight rolling (time_limit=3)")
    df = generate_aircraft_data(n=30, seed=200)
    t0 = time.perf_counter()
    res = run_rolling_horizon(df, "MILP", freeze_horizon=400, lookahead_horizon=1200, rolling_step=400, time_limit=3)
    elapsed = time.perf_counter() - t0
    print(f"    30 flights: {elapsed:.1f}s, {res['n_epochs']} epochs")
    assert "FAILED" not in res["status"], f"{res['status']}: {res.get('error','')}"
    assert res["violations"] == [], f"Violations: {res['violations']}"
    assert set(res["schedule"]["id"]) == set(df["id"])
    assert len(res["schedule"]["id"]) == len(set(res["schedule"]["id"]))
    assert res["n_epochs"] >= 2
    print("  PASS")

# 20. 60-flight performance (time_limit=3 per epoch)
def test_20_60_flight():
    print("Test 20: 60-flight performance (time_limit=3)")
    df = generate_aircraft_data(n=60, seed=300)
    t0 = time.perf_counter()
    res = run_rolling_horizon(df, "MILP", freeze_horizon=400, lookahead_horizon=1200, rolling_step=400, time_limit=3)
    elapsed = time.perf_counter() - t0
    print(f"    60 flights: {elapsed:.1f}s, {res['n_epochs']} epochs")
    assert "FAILED" not in res["status"], f"{res['status']}: {res.get('error','')}"
    assert res["violations"] == [], f"Violations: {res['violations']}"
    assert set(res["schedule"]["id"]) == set(df["id"])
    print("  PASS")

# 21. Phase 1/2A regression
def test_21_regression():
    print("Test 21: Phase 1/2A regression")
    import importlib
    for m in ("models.milp_solver","models.des_simulator","models.policies",
              "models.rolling_horizon","models.state_models"):
        importlib.import_module(m)
    from validation.synthetic_test import make_instance_1
    df = make_instance_1()
    res = get_schedule(df, "MILP")
    assert res is not None
    from models.milp_solver import verify_schedule
    assert verify_schedule(res, df) == []
    from models.state_models import build_epoch_state
    ep = build_epoch_state(df, res["schedule"], 0, 0, 200, 600, 200)
    assert ep.epoch_index == 0
    print("  PASS")


# 22. Cross-runway actual boundary
def test_22_cross_runway_boundary():
    print("Test 22: Cross-runway actual boundary")
    df = pd.DataFrame([
        {"id":"D1","recat":"D","operation":"DEP","runway":"25L","earliest":0,"target":0,"latest":600,"weight":1.0},
    ])
    b = BoundaryState(current_time=0, runway_boundaries={
        "25R": RunwayBoundary(runway="25R", last_flight_id="P",
            last_operation_type="ARR", last_recat="D",
            last_actual_start=100.0, runway_release_time=150.0),
        "25L": RunwayBoundary.empty("25L")})
    res = solve_milp(df, boundary=b)
    assert res is not None
    t = float(res["schedule"]["scheduled_time"].iloc[0])
    cross_req = cfg.CROSS_RWY_SEP.get(("ARR", "DEP"), 0)
    expected = 100.0 + cross_req
    assert t >= expected - 0.5, f"D1={t} < {expected} (cross-rwy boundary)"
    errs = verify_rolling_schedule(res["schedule"], df, boundary=b)
    assert errs == [], f"Boundary cross-rwy violations: {errs}"
    print("  PASS")

# 23. Verifier detects runway spoofing
def test_23_verifier_runway_spoofing():
    print("Test 23: Verifier detects runway spoofing")
    df = pd.DataFrame([
        {"id":"A1","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":600,"weight":1.0},
        {"id":"A2","recat":"D","operation":"ARR","runway":"25R","earliest":50,"target":80,"latest":680,"weight":1.0},
    ])
    # Craft output where A1 and A2 are on same runway at same time
    spoofed = pd.DataFrame([
        {"id":"A1","recat":"D","operation":"ARR","runway":"25R","target":0,"scheduled_time":0.0,"delay":0.0},
        {"id":"A2","recat":"D","operation":"ARR","runway":"25L","target":80,"scheduled_time":0.0,"delay":0.0},
    ])
    errs = verify_rolling_schedule(spoofed, df)
    meta_errs = [e for e in errs if "Metadata mismatch" in e and "runway" in e]
    assert len(meta_errs) >= 1, f"Verifier missed runway spoofing: {errs}"
    # Also test same-runway separation violation detection
    same_time = pd.DataFrame([
        {"id":"A1","recat":"D","operation":"ARR","runway":"25R","target":0,"scheduled_time":0.0,"delay":0.0},
        {"id":"A2","recat":"D","operation":"ARR","runway":"25R","target":80,"scheduled_time":0.0,"delay":0.0},
    ])
    errs2 = verify_rolling_schedule(same_time, df)
    sep_errs = [e for e in errs2 if "Wake/ROT" in e]
    assert len(sep_errs) >= 1, f"Verifier missed same-time separation: {errs2}"
    print("  PASS")

# 24. Initial EXECUTED history valid
def test_24_executed_history():
    print("Test 24: Initial EXECUTED history")
    df = pd.DataFrame([
        {"id":"E1","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":600,"weight":1.0},
        {"id":"F1","recat":"D","operation":"ARR","runway":"25R","earliest":50,"target":80,"latest":680,"weight":1.0},
        {"id":"D1","recat":"D","operation":"DEP","runway":"25L","earliest":0,"target":20,"latest":620,"weight":1.0},
    ])
    boundary = BoundaryState(
        current_time=80, epoch_index=0,
        runway_boundaries={
            "25R": RunwayBoundary(runway="25R", last_flight_id="E1",
                last_operation_type="ARR", last_recat="D",
                last_actual_start=0.0, runway_release_time=50.0),
            "25L": RunwayBoundary.empty("25L"),
        },
        executed_flight_ids=frozenset({"E1"}),
        committed_flight_ids=frozenset(),
    )
    isched = pd.DataFrame([
        {"id":"E1","scheduled_time":0.0,"recat":"D","operation":"ARR","runway":"25R","target":0,"delay":0.0},
    ])
    res = run_rolling_horizon(df, "MILP", epoch_start=80,
        freeze_horizon=300, lookahead_horizon=900, rolling_step=300,
        initial_boundary=boundary, initial_schedule=isched,
        initial_executed=["E1"])
    assert "FAILED" not in res["status"], f"EXECUTED history failed: {res['status']}: {res.get('error','')}"
    assert res["violations"] == [], f"Violations: {res['violations']}"
    assert set(res["schedule"]["id"]) == set(df["id"]), "ID coverage"
    # E1 must be in the schedule
    assert "E1" in set(res["schedule"]["id"]), "E1 missing"
    # F1 must respect separation from E1
    sched = res["schedule"]
    e1_t = float(sched[sched.id=="E1"]["scheduled_time"].iloc[0])
    f1_t = float(sched[sched.id=="F1"]["scheduled_time"].iloc[0])
    min_sep = max(cfg.RECAT_SAME_RWY[("D","D")], cfg.ROT_MEAN["D"])
    assert f1_t >= e1_t + min_sep - 0.5, f"F1={f1_t} too close to E1={e1_t}"
    # No self-boundary violation for E1
    self_viols = [v for v in res["violations"] if "E1" in v and "Boundary" in v]
    assert self_viols == [], f"Self-boundary violation for EXECUTED E1: {self_viols}"
    print("  PASS")

# 25. Freeze-edge correctness
def test_25_freeze_edge():
    print("Test 25: Freeze-edge correctness")
    df = generate_aircraft_data(n=20, seed=42)
    fh = 300; lh = 900; rs = 300
    res = run_rolling_horizon(df, "MILP", freeze_horizon=fh, lookahead_horizon=lh, rolling_step=rs)
    assert "FAILED" not in res["status"]
    for ep in res["epochs"]:
        fe = ep.freeze_end
        for fid in ep.flights_of(FlightStatus.COMMITTED):
            for rec in ep.boundary_state.pending_schedule_records:
                if rec.get("id") == fid:
                    st = float(rec["scheduled_time"])
                    assert st < fe, f"COMMITTED {fid} scheduled_time {st} >= freeze_end {fe}"
                    break
        for fid in ep.flights_of(FlightStatus.PLANNED):
            for rec in ep.boundary_state.pending_schedule_records:
                if rec.get("id") == fid:
                    st = float(rec["scheduled_time"])
                    assert st >= fe, f"PLANNED {fid} scheduled_time {st} < freeze_end {fe}"
                    break
    print("  PASS")

# 26. Fixed-anchor CPS
def test_26_fixed_anchor_cps():
    print("Test 26: Fixed-anchor CPS")
    df = pd.DataFrame([
        {"id":"FLEX","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":600,"weight":1.0},
        {"id":"FIX","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":100,"latest":600,"weight":1.0},
    ])
    fixed = pd.DataFrame([{"id":"FIX","scheduled_time":0.0}])
    res = get_schedule(df, "CPS", fixed_schedule=fixed)
    if res is not None:
        sched = res["schedule"].sort_values("scheduled_time")
        fix_t = float(sched[sched.id=="FIX"]["scheduled_time"].iloc[0])
        flex_t = float(sched[sched.id=="FLEX"]["scheduled_time"].iloc[0])
        assert fix_t == 0.0, f"FIX changed: {fix_t}"
        assert flex_t >= fix_t + max(cfg.RECAT_SAME_RWY[("D","D")], cfg.ROT_MEAN["D"]) - 0.5, \
            f"FLEX {flex_t} too close to FIX {fix_t}"
    print("  PASS")

# 27. Partial initial schedule canonicalization
def test_27_canonicalize_initial():
    print("Test 27: Partial initial schedule canonicalization")
    df = _small()
    # Provide initial_schedule with id + scheduled_time only (no metadata columns).
    isched = pd.DataFrame([{"id":"A1","scheduled_time":0.0}])
    res = run_rolling_horizon(df, "MILP", epoch_start=0,
        freeze_horizon=300, lookahead_horizon=900, rolling_step=300,
        initial_schedule=isched)
    assert "FAILED" not in res["status"], f"Canonicalization failed: {res['status']}"
    assert set(res["schedule"]["id"]) == set(df["id"])
    # A1 must retain correct metadata from input
    a1_row = res["schedule"][res["schedule"].id == "A1"].iloc[0]
    assert a1_row["runway"] == "25R"
    assert a1_row["operation"] == "ARR"
    assert a1_row["recat"] == "D"
    print("  PASS")

# 28. Initial metadata mismatch rejected at orchestrator level
def test_28_initial_metadata_reject():
    print("Test 28: Initial metadata mismatch rejected")
    df = _small()
    isched = pd.DataFrame([{"id":"A1","scheduled_time":0.0,"recat":"E"}])
    raised = False
    try:
        run_rolling_horizon(df, "MILP", epoch_start=0,
            freeze_horizon=300, lookahead_horizon=900, rolling_step=300,
            initial_schedule=isched)
    except ValueError as e:
        if "mismatch" in str(e).lower():
            raised = True
    assert raised, "Initial schedule metadata mismatch not rejected at orchestrator"
    print("  PASS")

# 29. Fallback top-level status correctness
def test_29_fallback_status():
    print("Test 29: Fallback top-level status")
    df = _small()
    res = run_rolling_horizon(df, "NONEXISTENT", freeze_horizon=500,
        lookahead_horizon=1000, rolling_step=500, fallback_policy="FCFS")
    assert "FAILED" not in res["status"], f"Fallback failed: {res['status']}"
    # Status must say "FCFS (fallback from NONEXISTENT)", not "NONEXISTENT"
    assert res["status"].startswith("FCFS"), \
        f"Fallback status should start with effective policy: {res['status']}"
    assert "fallback" in res["status"].lower(), \
        f"Fallback status missing 'fallback': {res['status']}"
    assert "NONEXISTENT" in res["status"], \
        f"Fallback status should mention failed primary: {res['status']}"
    print("  PASS")


def test_30_cbc_no_repo_artifacts_warm_start():
    print("Test 30: CBC temp files stay outside repository")
    import pulp
    from validation.synthetic_test import make_instance_1

    cwd = Path.cwd()
    for artifact in cwd.glob("VVTS_RWY_Schedule-pulp.*"):
        artifact.unlink()

    captured = []
    original_init = pulp.PULP_CBC_CMD.__init__

    def _capture_init(self, *args, **kwargs):
        captured.append({
            "warmStart": kwargs.get("warmStart"),
            "keepFiles": kwargs.get("keepFiles"),
        })
        return original_init(self, *args, **kwargs)

    pulp.PULP_CBC_CMD.__init__ = _capture_init
    try:
        res = solve_milp(make_instance_1(), warm_start=True)
    finally:
        pulp.PULP_CBC_CMD.__init__ = original_init

    assert res is not None
    assert captured, "CBC solver was not constructed"
    assert captured[-1]["warmStart"] is True
    expected_keep = (sys.platform == "win32")
    assert captured[-1]["keepFiles"] is expected_keep, captured[-1]
    leftovers = list(cwd.glob("VVTS_RWY_Schedule-pulp.*"))
    assert leftovers == [], f"CBC artefacts leaked into repository: {leftovers}"
    print("  PASS")


def test_31_boundary_skips_all_executed_history():
    print("Test 31: Boundary verifier skips all EXECUTED history")
    df = pd.DataFrame([
        {"id":"E1","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":600,"weight":1.0},
        {"id":"E2","recat":"D","operation":"ARR","runway":"25R","earliest":80,"target":80,"latest":680,"weight":1.0},
        {"id":"F1","recat":"D","operation":"ARR","runway":"25R","earliest":160,"target":160,"latest":760,"weight":1.0},
        {"id":"D1","recat":"D","operation":"DEP","runway":"25L","earliest":220,"target":220,"latest":820,"weight":1.0},
    ])
    sched = pd.DataFrame([
        {"id":"E1","recat":"D","operation":"ARR","runway":"25R","target":0,"scheduled_time":0.0,"delay":0.0},
        {"id":"E2","recat":"D","operation":"ARR","runway":"25R","target":80,"scheduled_time":80.0,"delay":0.0},
        {"id":"F1","recat":"D","operation":"ARR","runway":"25R","target":160,"scheduled_time":160.0,"delay":0.0},
        {"id":"D1","recat":"D","operation":"DEP","runway":"25L","target":220,"scheduled_time":220.0,"delay":0.0},
    ])
    boundary = BoundaryState(
        current_time=160, epoch_index=0,
        runway_boundaries={
            "25R": RunwayBoundary(runway="25R", last_flight_id="E2",
                last_operation_type="ARR", last_recat="D",
                last_actual_start=80.0, runway_release_time=130.0),
            "25L": RunwayBoundary.empty("25L"),
        },
        executed_flight_ids=frozenset({"E1", "E2"}),
    )

    errs = verify_rolling_schedule(sched, df, boundary=boundary)
    assert errs == [], f"Verifier should ignore all executed history: {errs}"

    bad_future = sched.copy()
    bad_future.loc[bad_future.id == "F1", "scheduled_time"] = 120.0
    future_errs = verify_rolling_schedule(bad_future, df, boundary=boundary)
    assert any("Boundary same-rwy" in e and "F1" in e for e in future_errs), \
        f"Future flight boundary violation not detected: {future_errs}"

    bad_cross = sched.copy()
    bad_cross.loc[bad_cross.id == "D1", "scheduled_time"] = 100.0
    cross_errs = verify_rolling_schedule(bad_cross, df, boundary=boundary)
    assert any("Boundary cross-rwy" in e and "D1" in e for e in cross_errs), \
        f"Future cross-runway boundary violation not detected: {cross_errs}"
    print("  PASS")


def test_32_executed_not_reoptimized():
    print("Test 32: EXECUTED flights are not re-optimized")
    df = pd.DataFrame([
        {"id":"E1","recat":"D","operation":"ARR","runway":"25R","earliest":0,"target":0,"latest":600,"weight":1.0},
        {"id":"E2","recat":"D","operation":"ARR","runway":"25R","earliest":80,"target":80,"latest":680,"weight":1.0},
        {"id":"F1","recat":"D","operation":"ARR","runway":"25R","earliest":160,"target":160,"latest":760,"weight":1.0},
        {"id":"D1","recat":"D","operation":"DEP","runway":"25L","earliest":220,"target":220,"latest":820,"weight":1.0},
    ])
    boundary = BoundaryState(
        current_time=160, epoch_index=0,
        runway_boundaries={
            "25R": RunwayBoundary(runway="25R", last_flight_id="E2",
                last_operation_type="ARR", last_recat="D",
                last_actual_start=80.0, runway_release_time=130.0),
            "25L": RunwayBoundary.empty("25L"),
        },
        executed_flight_ids=frozenset({"E1", "E2"}),
    )
    isched = pd.DataFrame([
        {"id":"E1","scheduled_time":0.0,"recat":"D","operation":"ARR","runway":"25R","target":0,"delay":0.0},
        {"id":"E2","scheduled_time":80.0,"recat":"D","operation":"ARR","runway":"25R","target":80,"delay":0.0},
    ])
    res = run_rolling_horizon(df, "MILP", epoch_start=160,
        freeze_horizon=300, lookahead_horizon=900, rolling_step=300,
        initial_boundary=boundary, initial_schedule=isched,
        initial_executed=["E1", "E2"])
    assert "FAILED" not in res["status"], f"{res['status']}: {res.get('error','')}"
    assert res["violations"] == []
    elog = res["epoch_log"]
    assert int(elog.iloc[0]["n_executed"]) == 2, elog
    assert set(res["schedule"]["id"]) == set(df["id"])
    assert float(res["schedule"][res["schedule"].id == "E1"]["scheduled_time"].iloc[0]) == 0.0
    assert float(res["schedule"][res["schedule"].id == "E2"]["scheduled_time"].iloc[0]) == 80.0
    print("  PASS")


def test_33_solver_status_mapping():
    print("Test 33: Solver status mapping")
    assert _classify_solver_status(
        pulp.LpStatusOptimal,
        pulp.LpSolutionOptimal,
    ) == SolverStatus.OPTIMAL
    assert _classify_solver_status(
        pulp.LpStatusOptimal,
        pulp.LpSolutionIntegerFeasible,
    ) == SolverStatus.FEASIBLE
    assert _classify_solver_status(
        pulp.LpStatusInfeasible,
        pulp.LpSolutionInfeasible,
    ) == SolverStatus.INFEASIBLE
    assert _classify_solver_status(
        pulp.LpStatusNotSolved,
        pulp.LpSolutionNoSolutionFound,
    ) == SolverStatus.NO_SOLUTION
    print("  PASS")


def run_all():
    tests = [(f"{i+1:02d}", globals()[f"test_{i+1:02d}_{n}"])
             for i, n in enumerate([
                 "np_str_normalize","rolling_milp","rolling_fcfs","rolling_cps",
                 "post_freeze_epoch","commitment_persistence","metadata_mismatch",
                 "boundary_committed_missing_fixed","duplicate_input",
                 "dup_initial_schedule","unknown_initial_schedule",
                 "final_violations_fail","fixed_anchor_order","sparse_gap",
                 "fallback_triggered","primary_exception_diagnostics",
                 "same_runway_boundary","release_not_sep","dense_30",
                 "60_flight","regression",
                 "cross_runway_boundary","verifier_runway_spoofing",
                 "executed_history","freeze_edge","fixed_anchor_cps",
                 "canonicalize_initial","initial_metadata_reject",
                 "fallback_status","cbc_no_repo_artifacts_warm_start",
                 "boundary_skips_all_executed_history",
                 "executed_not_reoptimized","solver_status_mapping"])]
    results = {}
    for tid, fn in tests:
        try:
            fn(); results[tid] = True
        except AssertionError as e:
            print(f"  FAILED: {e}"); results[tid] = False
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}"); results[tid] = False
    print("=" * 60)
    passed = sum(1 for v in results.values() if v)
    for tid, ok in results.items():
        print(f"  Test {tid}: {'PASS' if ok else 'FAIL'}")
    print(f"\n  Overall: {passed}/{len(results)} passed")
    print("=" * 60)
    return all(results.values())

if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
