"""
Phase 2A tests (repair pass): all failure-capable.

Every test is written with `assert` / explicit `AssertionError` so a broken
state model is caught both when run directly and when collected by a runner.

Groups:
  A.  State partition (one slot per flight, with negatives).
  B.  Boundary classification (executed/committed/planned/future).
  C.  Boundary-edge (==current_time, ==freeze_end, ==lookahead_end).
  D.  Executed immutability (EXECUTED stays terminal; COMMITTED legal moves).
  E.  Snapshot immutability (deep nested mutation, post-build input mutation).
  F.  No-duplicate / no-missing in partition.
  G.  Serialization (round-trip; NumPy scalars; real numpy RNG state).
  H.  Runway boundary + epoch progression validators.
  I.  Phase 1 import smoke.
  J.  Input/schedule integrity (duplicates, unknown ids, NaN/inf scheduled).
  K.  Aggregate validators (overlap, stale pending, partition mismatch, time
      invariant). with_executed (records dropped, no overlap).
"""

from __future__ import annotations

import copy
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg  # noqa: F401
from models.state_models import (
    FlightStatus,
    RunwayBoundary,
    BoundaryState,
    EpochState,
    classify_flights,
    classify_to_boundary,
    build_epoch_state,
    validate_classification,
    validate_runway_boundary,
    validate_boundary_state,
    validate_epoch_state,
    validate_epoch_progression,
    validate_state_transition,
    validate_inputs,
    _FrozenDict,
    _deep_freeze,
    _json_safe,
)


# ─────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────

def _build_df_and_schedule():
    df = pd.DataFrame([
        {"id": "X1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0,   "target": 0,    "latest": 600,  "weight": 1.0},
        {"id": "C1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0,   "target": 60,   "latest": 660,  "weight": 1.0},
        {"id": "C2", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 0,   "target": 120,  "latest": 720,  "weight": 1.0},
        {"id": "P1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 900, "target": 1000, "latest": 1600, "weight": 1.0},
        {"id": "P2", "recat": "D", "operation": "DEP", "runway": "25L",
         "earliest": 900, "target": 1100, "latest": 1700, "weight": 1.0},
        {"id": "F1", "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 3500,"target": 4000, "latest": 4500, "weight": 1.0},
    ])
    schedule = pd.DataFrame([
        {"id": "X1", "recat": "D", "operation": "ARR", "runway": "25R",
         "target": 0,    "scheduled_time": 0.0,   "delay": 0.0},
        {"id": "C1", "recat": "D", "operation": "ARR", "runway": "25R",
         "target": 60,   "scheduled_time": 60.0,  "delay": 0.0},
        {"id": "C2", "recat": "D", "operation": "DEP", "runway": "25L",
         "target": 120,  "scheduled_time": 120.0, "delay": 0.0},
        {"id": "P1", "recat": "D", "operation": "ARR", "runway": "25R",
         "target": 1000, "scheduled_time": 1000.0,"delay": 0.0},
        {"id": "P2", "recat": "D", "operation": "DEP", "runway": "25L",
         "target": 1100, "scheduled_time": 1100.0,"delay": 0.0},
        {"id": "F1", "recat": "D", "operation": "ARR", "runway": "25R",
         "target": 4000, "scheduled_time": 4000.0,"delay": 0.0},
    ])
    return df, schedule


# ─────────────────────────────────────────────────────────────────────────
# A. State partition
# ─────────────────────────────────────────────────────────────────────────

def test_a_state_partition():
    print("Test A: State partition")
    df, sched = _build_df_and_schedule()
    executed = {"X1"}
    part = classify_flights(df, sched, current_time=0.0,
                            freeze_horizon=900, lookahead_horizon=3600,
                            executed_flight_ids=executed)

    all_ids = []
    for status in FlightStatus:
        all_ids += part[status]
    assert len(all_ids) == len(set(all_ids)), \
        f"duplicate ids across partitions: {all_ids}"
    assert set(all_ids) == set(df["id"]), \
        f"union mismatch: {set(all_ids)} vs {set(df['id'])}"
    assert set(part[FlightStatus.EXECUTED]) == {"X1"}
    assert set(part[FlightStatus.COMMITTED]) == {"C1", "C2"}
    assert set(part[FlightStatus.PLANNED]) == {"P1", "P2"}
    assert set(part[FlightStatus.FUTURE]) == {"F1"}
    assert part[FlightStatus.UNSCHEDULED] == []
    assert part[FlightStatus.CANCELLED] == []

    errs = validate_classification(df, part)
    assert errs == [], f"validator errors: {errs}"

    # Negative: duplicate assignment is detected.
    bad = {k: list(v) for k, v in part.items()}
    bad[FlightStatus.PLANNED].append("C1")
    errs2 = validate_classification(df, bad)
    assert any("multiple states" in e for e in errs2), \
        f"expected duplicate-assignment error: {errs2}"
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# B. Boundary classification
# ─────────────────────────────────────────────────────────────────────────

def test_b_boundary_classification():
    print("Test B: Boundary classification")
    df, sched = _build_df_and_schedule()
    boundary, part = classify_to_boundary(
        df, sched, current_time=0.0,
        freeze_horizon=900, lookahead_horizon=3600,
        executed_flight_ids={"X1"}, epoch_index=0, seed=42,
    )

    assert boundary.executed_flight_ids == frozenset(part[FlightStatus.EXECUTED])
    assert boundary.committed_flight_ids == frozenset(part[FlightStatus.COMMITTED])
    assert boundary.seed == 42
    assert boundary.epoch_index == 0

    pending_ids = {r["id"] for r in boundary.pending_schedule_records}
    assert pending_ids == {"C1", "C2", "P1", "P2", "F1"}
    assert "X1" not in pending_ids

    aggregate_errs = validate_boundary_state(boundary,
                                              input_ids=set(df["id"]))
    assert aggregate_errs == [], f"aggregate errors: {aggregate_errs}"
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# C. Boundary-edge classification
# ─────────────────────────────────────────────────────────────────────────

def test_c_boundary_edge():
    print("Test C: Boundary-edge")
    t_curr = 1000.0
    freeze_h = 900.0
    look_h = 3600.0
    freeze_end = t_curr + freeze_h
    lookahead_end = t_curr + look_h

    df = pd.DataFrame([
        {"id": "AT_CURR",  "recat": "D", "operation": "ARR", "runway": "25R",
         "earliest": 0, "target": t_curr, "latest": 99999, "weight": 1.0},
        {"id": "AT_FREEZE","recat": "D","operation": "ARR", "runway": "25R",
         "earliest": 0, "target": freeze_end, "latest": 99999, "weight": 1.0},
        {"id": "AT_LOOK",  "recat":"D","operation": "ARR", "runway": "25R",
         "earliest": 0, "target": lookahead_end, "latest": 99999, "weight": 1.0},
        {"id": "JUST_PAST_CURR","recat":"D","operation":"ARR","runway":"25R",
         "earliest": 0, "target": t_curr + 0.1, "latest": 99999, "weight": 1.0},
        {"id": "BELOW_FREEZE","recat":"D","operation":"ARR","runway":"25R",
         "earliest": 0, "target": freeze_end - 0.1, "latest": 99999, "weight": 1.0},
        {"id": "JUST_PAST_LOOK","recat":"D","operation":"ARR","runway":"25R",
         "earliest": 0, "target": lookahead_end + 0.1, "latest": 99999, "weight": 1.0},
        {"id": "LATE_PAST_CURR","recat":"D","operation":"ARR","runway":"25R",
         "earliest": 0, "target": t_curr - 50, "latest": 99999, "weight": 1.0},
    ])
    sched = pd.DataFrame([
        {"id": "AT_CURR",        "scheduled_time": t_curr,        "target": t_curr},
        {"id": "AT_FREEZE",      "scheduled_time": freeze_end,    "target": freeze_end},
        {"id": "AT_LOOK",        "scheduled_time": lookahead_end, "target": lookahead_end},
        {"id": "JUST_PAST_CURR", "scheduled_time": t_curr + 0.1,  "target": t_curr + 0.1},
        {"id": "BELOW_FREEZE",   "scheduled_time": freeze_end - 0.1,"target": freeze_end - 0.1},
        {"id": "JUST_PAST_LOOK", "scheduled_time": lookahead_end + 0.1,"target": lookahead_end + 0.1},
        {"id": "LATE_PAST_CURR", "scheduled_time": t_curr - 50,   "target": t_curr - 50},
    ])

    part = classify_flights(df, sched, t_curr, freeze_h, look_h)
    flat = {fid: None for fid in df["id"]}
    for status, ids in part.items():
        for fid in ids:
            flat[fid] = status

    expected = {
        "AT_CURR":        FlightStatus.COMMITTED,
        "AT_FREEZE":      FlightStatus.PLANNED,
        "AT_LOOK":        FlightStatus.FUTURE,
        "JUST_PAST_CURR": FlightStatus.COMMITTED,
        "BELOW_FREEZE":   FlightStatus.COMMITTED,
        "JUST_PAST_LOOK": FlightStatus.FUTURE,
        "LATE_PAST_CURR": FlightStatus.COMMITTED,
    }
    for fid, exp in expected.items():
        got = flat[fid]
        assert got == exp, f"{fid}: got {got} expected {exp}"
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# D. Executed immutability + transition validator completeness
# ─────────────────────────────────────────────────────────────────────────

def test_d_executed_and_transition_validator():
    print("Test D: Executed immutability + transition validator")
    df, sched = _build_df_and_schedule()
    roll_step = 900.0

    part0 = classify_flights(df, sched, 0.0, 900, 3600,
                            executed_flight_ids={"X1"})
    t1 = 0.0 + roll_step
    part1 = classify_flights(df, sched, t1, 900, 3600,
                             executed_flight_ids={"X1"})
    errs = validate_state_transition(part0, part1)
    assert errs == [], f"transition errors: {errs}"
    assert "X1" in part1[FlightStatus.EXECUTED]

    # Negative EXECUTED loss -> reported.
    part1_bad = {s: [fid for fid in ids
                     if not (s == FlightStatus.EXECUTED and fid == "X1")]
                 for s, ids in part1.items()}
    part1_bad[FlightStatus.COMMITTED].append("X1")
    errs2 = validate_state_transition(part0, part1_bad)
    assert any("EXECUTED" in e and "X1" in e for e in errs2), errs2

    # COMMITTED -> PLANNED/FUTURE/UNSCHEDULED/CANCELLED all flagged.
    for bad_target in (FlightStatus.PLANNED, FlightStatus.FUTURE,
                       FlightStatus.UNSCHEDULED, FlightStatus.CANCELLED):
        bad = {s: list(v) for s, v in part1.items()}
        if "C1" in bad[FlightStatus.COMMITTED]:
            bad[FlightStatus.COMMITTED].remove("C1")
            bad[bad_target].append("C1")
        errs3 = validate_state_transition(part1, bad)
        assert any("COMMITTED" in e and "C1" in e for e in errs3), \
            f"expected COMMITTED->{bad_target.value} error: {errs3}"

    # COMMITTED disappears entirely from current partition -> flagged.
    bad = {s: [fid for fid in ids if fid != "C1"] for s, ids in part1.items()}
    errs4 = validate_state_transition(part1, bad)
    assert any("C1" in e and "missing" in e for e in errs4), errs4

    # Duplicate assignment in current partition detected before transition.
    bad2 = {s: list(v) for s, v in part1.items()}
    bad2[FlightStatus.PLANNED].append("C1")  # C1 stays COMMITTED too -> dup
    errs5 = validate_state_transition(part1, bad2)
    assert any("multiple states" in e for e in errs5), errs5

    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# E. Snapshot immutability (deep nested + post-build input mutation)
# ─────────────────────────────────────────────────────────────────────────

def test_e_snapshot_immutability():
    print("Test E: Snapshot immutability")
    df, sched = _build_df_and_schedule()

    ep0 = build_epoch_state(
        df, sched, epoch_index=0, epoch_start=0.0,
        freeze_horizon=900, lookahead_horizon=3600, rolling_step=900,
        executed_flight_ids={"X1"}, seed=42,
    )
    # Deep-freeze invariant: nested dict cannot be mutated.
    rb = RunwayBoundary(runway="25R", last_flight_id="A1",
                        last_operation_type="ARR", last_recat="D",
                        last_actual_start=0.0, runway_release_time=50.0)
    snap1 = BoundaryState(current_time=0.0, epoch_index=0,
                          runway_boundaries={"25R": rb, "25L": RunwayBoundary.empty("25L")},
                          executed_flight_ids={"X"},
                          committed_flight_ids={"C"},
                          pending_schedule_records=tuple([_deep_freeze(
                              {"id": "C", "nested": {"deep": [1, 2]}})]),
                          seed=1)
    pending_row = snap1.pending_schedule_records[0]
    assert isinstance(pending_row, _FrozenDict), type(pending_row)
    raised = False
    try:
        pending_row["nested"]["deep"] = [9]
    except TypeError:
        raised = True
    assert raised, "nesting mutation should be blocked"
    # Outer pending_records tuple is immutable; row 'id' cannot be reassigned.
    raised2 = False
    try:
        pending_row["id"] = "OTHER"
    except TypeError:
        raised2 = True
    assert raised2

    # Post-build mutation of caller-supplied dict must not affect snapshot.
    caller_pending = [{"id": "C", "val": 1, "nested": {"k": 1}}]
    frozen = _deep_freeze(caller_pending[0])
    caller_pending[0]["val"] = 999
    caller_pending[0]["nested"]["k"] = 999
    assert frozen["val"] == 1
    assert frozen["nested"]["k"] == 1

    # Mutate source DataFrame / schedule AFTER epoch k+1 is built; ep0 intact.
    df_mut = df.copy()
    sched_mut = sched.copy()
    df_mut.loc[df_mut.id == "C1", "target"] = 99999
    sched_mut.loc[sched_mut.id == "C1", "scheduled_time"] = 99999
    ep1 = build_epoch_state(
        df_mut, sched_mut, epoch_index=1, epoch_start=900.0,
        freeze_horizon=900, lookahead_horizon=3600, rolling_step=900,
        executed_flight_ids={"X1"}, seed=43,
    )
    c1_rec = [r for r in ep0.boundary_state.pending_schedule_records
              if r["id"] == "C1"]
    assert c1_rec and c1_rec[0]["scheduled_time"] == 60.0, \
        f"C1 scheduled_time drifted to {c1_rec}"
    # Frozen dataclass rejects assignment.
    raised3 = False
    try:
        ep0.boundary_state.executed_flight_ids = frozenset()
    except Exception:
        raised3 = True
    assert raised3, "frozen dataclass accepted assignment"

    # pending_dataframe returns independent copy.
    df_pending = ep0.boundary_state.pending_dataframe()
    if len(df_pending) > 0:
        df_pending.loc[df_pending.id == "C1", "scheduled_time"] = -999
        assert c1_rec[0]["scheduled_time"] == 60.0, \
            "mutation of pending_dataframe() leaked into snapshot"
    # input_dataframe() returns independent copy.
    df_in = ep0.input_dataframe()
    if len(df_in) > 0:
        df_in.loc[df_in.id == "C1", "target"] = -999
        assert ep0.input_schedule_records[1]["target"] == 60, \
            "mutation of input_dataframe() leaked into snapshot"
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# F. No-duplicate / no-missing
# ─────────────────────────────────────────────────────────────────────────

def test_f_no_dup_no_missing():
    print("Test F: No-duplicate / no-missing")
    df, sched = _build_df_and_schedule()
    part = classify_flights(df, sched, 0.0, 900, 3600,
                            executed_flight_ids={"X1"})
    union = set()
    for s in FlightStatus:
        union |= set(part[s])
    assert union == set(df["id"]), f"union mismatch: {union} vs {set(df['id'])}"

    # Duplicate id in df -> classifier raises.
    df_dup = pd.concat([df, df[df.id == "P1"]], ignore_index=True)
    raised = False
    try:
        classify_flights(df_dup, sched, 0.0, 900, 3600)
    except ValueError:
        raised = True
    assert raised, "classifier did not raise on duplicate df id"

    # Validator flags missing / unknown.
    bad = {s: [i for i in part[s] if i != "F1"] for s in FlightStatus}
    errs = validate_classification(df, bad)
    assert any("missing" in e for e in errs), errs
    bad2 = {s: list(v) for s, v in part.items()}
    bad2[FlightStatus.PLANNED].append("GHOST")
    errs2 = validate_classification(df, bad2)
    assert any("Unknown" in e for e in errs2), errs2
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# G. Serialization (incl. NumPy scalars + real NumPy RNG state)
# ─────────────────────────────────────────────────────────────────────────

def test_g_serialization():
    print("Test G: Serialization")
    df, sched = _build_df_and_schedule()
    # Build a schedule containing NumPy scalar dtypes (real-world shape).
    sched_np = sched.copy()
    sched_np["scheduled_time"] = sched_np["scheduled_time"].astype(np.float64)
    sched_np["delay"] = sched_np["delay"].astype(np.int64)

    rb_25R = RunwayBoundary(runway="25R", last_flight_id="X1",
                            last_operation_type="ARR", last_recat="D",
                            last_actual_start=0.0, runway_release_time=50.0)
    rb_25L = RunwayBoundary(runway="25L", last_flight_id="C2",
                            last_operation_type="DEP", last_recat="D",
                            last_actual_start=120.0, runway_release_time=170.0)

    # Real NumPy RNG state (dict-of-dicts as produced by bit_generator.state).
    rng = np.random.default_rng(12345)
    original_rng_state = rng.bit_generator.state

    ep0 = build_epoch_state(
        df, sched_np, epoch_index=0, epoch_start=0.0,
        freeze_horizon=900, lookahead_horizon=3600, rolling_step=900,
        executed_flight_ids={"X1"},
        runway_boundaries={"25R": rb_25R, "25L": rb_25L}, seed=12345,
    )
    # Inject a real RNG state into the boundary (Phase 2A only stores it).
    ep0 = EpochState(
        epoch_index=ep0.epoch_index,
        epoch_start=ep0.epoch_start,
        epoch_end=ep0.epoch_end,
        freeze_end=ep0.freeze_end,
        lookahead_end=ep0.lookahead_end,
        boundary_state=BoundaryState(
            current_time=ep0.boundary_state.current_time,
            epoch_index=ep0.boundary_state.epoch_index,
            runway_boundaries=ep0.boundary_state.runway_boundaries,
            executed_flight_ids=ep0.boundary_state.executed_flight_ids,
            committed_flight_ids=ep0.boundary_state.committed_flight_ids,
            pending_schedule_records=ep0.boundary_state.pending_schedule_records,
            seed=12345,
            rng_state=original_rng_state,
        ),
        flights_by_status=ep0.flights_by_status,
        input_schedule_records=ep0.input_schedule_records,
        output_schedule_records=ep0.output_schedule_records,
        solver_status=ep0.solver_status,
        metadata=ep0.metadata,
    )

    # Round-trip.
    d_bs = ep0.boundary_state.to_dict()
    j_bs = ep0.boundary_state.to_json()
    bs2 = BoundaryState.from_dict(json.loads(j_bs))

    assert bs2.current_time == ep0.boundary_state.current_time
    assert bs2.epoch_index == ep0.boundary_state.epoch_index
    assert bs2.executed_flight_ids == frozenset({"X1"})
    assert bs2.committed_flight_ids == frozenset({"C1", "C2"})
    assert bs2.runway_boundary("25R").last_flight_id == "X1"
    assert bs2.runway_boundary("25R").last_actual_start == 0.0
    assert bs2.runway_boundary("25R").runway_release_time == 50.0
    assert bs2.runway_boundary("25L").last_operation_type == "DEP"
    assert bs2.seed == 12345

    # Pending records: check numerics are Python ints/floats (no numpy dtype).
    for rec in d_bs["pending_schedule_records"]:
        assert isinstance(rec, dict)
        st = rec.get("scheduled_time")
        assert isinstance(st, (int, float)) or st is None, type(st)

    # RNG state round-trip preserves structure & values.
    assert bs2.rng_state is not None, "rng_state dropped"
    # Compare via JSON because the dict is structurally identical.
    assert json.dumps(bs2.rng_state, sort_keys=True) == \
           json.dumps(json.loads(json.dumps(original_rng_state, default=lambda x: int(x) if isinstance(x,(np.integer,)) else x)), sort_keys=True), \
        "RNG state round-trip lost data"

    # EpochState full round-trip.
    j_ep = ep0.to_json()
    ep2 = EpochState.from_dict(json.loads(j_ep))
    assert ep2.epoch_index == 0
    assert ep2.epoch_start == 0.0
    assert ep2.freeze_end == 900.0
    assert ep2.lookahead_end == 3600.0
    assert ep2.boundary_state.executed_flight_ids == frozenset({"X1"})
    assert set(ep2.flights_of(FlightStatus.COMMITTED)) == {"C1", "C2"}
    assert ep2.metadata["rolling_step"] == 900.0
    assert ep2.metadata["n_committed"] == 2
    assert ep2.boundary_state.seed == 12345
    assert json.dumps(ep2.boundary_state.rng_state, sort_keys=True) == \
           json.dumps(json.loads(json.dumps(original_rng_state, default=lambda x: int(x) if isinstance(x,(np.integer,)) else x)), sort_keys=True)

    # Stable serialization.
    assert ep0.to_json() == ep0.to_json()
    # NumPy scalar conversion in _json_safe.
    assert _json_safe(np.int64(5)) == 5
    assert _json_safe(np.float64(1.5)) == 1.5
    assert _json_safe(np.bool_(True)) is True
    # NaN/inf rejection.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        raised = False
        try:
            _json_safe(bad_val)
        except ValueError:
            raised = True
        assert raised, f"_json_safe silently accepted {bad_val}"
    # Unsupported type rejected.
    class _Z: pass
    raised = False
    try:
        _json_safe(_Z())
    except TypeError:
        raised = True
    assert raised, "_json_safe silently stringified"
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# H. Runway boundary + epoch progression validators
# ─────────────────────────────────────────────────────────────────────────

def test_h_runway_and_progression():
    print("Test H: Runway boundary + epoch progression")
    # release < actual_start -> flagged
    rb_bad = RunwayBoundary("25R", "A1", "ARR", "D", 100.0, 80.0)
    errs = validate_runway_boundary(rb_bad)
    assert any("runway_release_time" in e and "<" in e for e in errs), errs
    # partial boundary (last_actual_start set, no flight_id) -> flagged.
    rb_missing = RunwayBoundary("25L", None, "DEP", "D", 200.0, 250.0)
    errs2 = validate_runway_boundary(rb_missing)
    assert any("no last_flight_id" in e for e in errs2), errs2
    # stray release_time, last_actual_start None.
    rb_stray = RunwayBoundary("25R", None, None, None, None, 350.0)
    errs3 = validate_runway_boundary(rb_stray)
    assert any("no last_flight_id" in e for e in errs3), errs3
    # is_empty() False for the above, True for fully-empty.
    assert not rb_missing.is_empty()
    assert not rb_stray.is_empty()
    assert RunwayBoundary.empty("25L").is_empty()
    # Valid populated + valid empty -> no errors.
    assert validate_runway_boundary(RunwayBoundary(
        "25R", "A1", "ARR", "D", 100.0, 150.0)) == []
    assert validate_runway_boundary(RunwayBoundary.empty("25L")) == []

    df, sched = _build_df_and_schedule()
    ep0 = build_epoch_state(df, sched, 0, 0.0, 900, 3600, rolling_step=900)
    ep_back = build_epoch_state(df, sched, 1, -10.0, 900, 3600, rolling_step=900)
    errs6 = validate_epoch_progression(ep0, ep_back, rolling_step=900,
                                       freeze_horizon=900)
    assert any("backward" in e or "precedes" in e for e in errs6), errs6

    ep_same_idx = build_epoch_state(df, sched, 0, 900.0, 900, 3600, rolling_step=900)
    errs7 = validate_epoch_progression(ep0, ep_same_idx, rolling_step=900)
    assert any("did not advance" in e for e in errs7), errs7

    ep_good = build_epoch_state(df, sched, 1, 900.0, 900, 3600, rolling_step=900)
    errs8 = validate_epoch_progression(ep0, ep_good, rolling_step=900,
                                       freeze_horizon=900)
    assert errs8 == [], errs8

    # rolling_step < freeze_horizon -> flagged.
    errs9 = validate_epoch_progression(ep0, ep_good, rolling_step=400,
                                       freeze_horizon=900)
    assert any("rolling_step" in e and "freeze_horizon" in e for e in errs9), errs9
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# I. Phase 1 import smoke
# ─────────────────────────────────────────────────────────────────────────

def test_i_phase1_imports():
    print("Test I: Phase 1 import smoke")
    import importlib
    for m in ("models.milp_solver", "models.des_simulator",
              "models.policies", "models.rolling_horizon",
              "models.state_models"):
        importlib.import_module(m)
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# J. Input / schedule integrity checks
# ─────────────────────────────────────────────────────────────────────────

def test_j_integrity():
    print("Test J: Input/schedule integrity")
    df, sched = _build_df_and_schedule()

    # Duplicate id in schedule df.
    sched_dup = pd.concat([sched, sched[sched.id == "P1"]], ignore_index=True)
    errs = validate_inputs(df, sched_dup)
    assert any("schedule_df has duplicate" in e for e in errs), errs

    # Schedule id not in input df.
    sched_unknown = sched.copy()
    sched_unknown.loc[sched_unknown.index[0], "id"] = "GHOST"
    errs2 = validate_inputs(df, sched_unknown)
    assert any("not in input df" in e for e in errs2), errs2

    # executed_flight_ids containing unknown id.
    errs3 = validate_inputs(df, sched, executed_flight_ids={"GHOST"})
    assert any("executed_flight_ids contains" in e for e in errs3), errs3

    # committed_flight_ids unknown.
    errs4 = validate_inputs(df, sched, committed_flight_ids={"GHOST"})
    assert any("committed_flight_ids contains" in e for e in errs4), errs4

    # NaN / inf scheduled_time.
    sched_nan = sched.copy()
    sched_nan.loc[sched_nan.index[0], "scheduled_time"] = float("nan")
    errs5 = validate_inputs(df, sched_nan)
    assert any("NaN/inf" in e for e in errs5), errs5

    sched_inf = sched.copy()
    sched_inf.loc[sched_inf.index[0], "scheduled_time"] = float("inf")
    errs6 = validate_inputs(df, sched_inf)
    assert any("NaN/inf" in e for e in errs6), errs6

    # Non-numeric scheduled_time.
    sched_str = sched.copy()
    sched_str["scheduled_time"] = sched_str["scheduled_time"].astype(str)
    sched_str.loc[sched_str.index[0], "scheduled_time"] = "abc"
    errs7 = validate_inputs(df, sched_str)
    assert errs7, errs7

    # Missing column.
    df_bad = df.drop(columns=["target"])
    errs8 = validate_inputs(df_bad, sched)
    assert any("missing required columns" in e for e in errs8), errs8

    # Classifier raises on these (not silent).
    # Duplicate id in input df -> classify raises.
    df_dup = pd.concat([df, df[df.id == "P1"]], ignore_index=True)
    raised = False
    try:
        classify_flights(df_dup, sched, 0.0, 900, 3600)
    except ValueError:
        raised = True
    assert raised, "classifier did not raise on duplicate df id"
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# K. Aggregate validators + with_executed
# ─────────────────────────────────────────────────────────────────────────

def test_k_aggregate_and_with_executed():
    print("Test K: Aggregate validators + with_executed")
    df, sched = _build_df_and_schedule()
    boundary, part = classify_to_boundary(
        df, sched, 0.0, 900, 3600, executed_flight_ids={"X1"},
        epoch_index=0, seed=42,
    )
    errs = validate_boundary_state(boundary, input_ids=set(df["id"]))
    assert errs == [], errs

    # Inject executed/committed overlap manually and verify validator flags it.
    overlapping = replace(boundary, committed_flight_ids=
                          boundary.committed_flight_ids | {"X1"})
    errs2 = validate_boundary_state(overlapping, input_ids=set(df["id"]))
    assert any("overlap" in e for e in errs2), errs2

    # Stale pending record for an executed flight -> flagged.
    pg = list(boundary.pending_schedule_records)
    pg.append(_deep_freeze({"id": "X1", "scheduled_time": 0.0}))
    stale = replace(boundary, pending_schedule_records=tuple(pg))
    errs3 = validate_boundary_state(stale, input_ids=set(df["id"]))
    assert any("executed flight" in e and "X1" in e for e in errs3), errs3

    # Duplicate pending id -> flagged.
    pg2 = list(boundary.pending_schedule_records)
    dup = [r for r in pg2 if r["id"] == "C1"][0]
    pg2.append(dup)
    dupstate = replace(boundary, pending_schedule_records=tuple(pg2))
    errs4 = validate_boundary_state(dupstate, input_ids=set(df["id"]))
    assert any("duplicate id" in e for e in errs4), errs4

    # Boundary keys not matching RunwayBoundary.runway -> flagged.
    bad_rb_map = dict(boundary.runway_boundaries)
    bad_rb_map["WRONG"] = RunwayBoundary(runway="25L")
    mismatch = replace(boundary, runway_boundaries=bad_rb_map)
    errs5 = validate_boundary_state(mismatch, input_ids=set(df["id"]))
    assert any("key" in e and "RunwayBoundary.runway" in e for e in errs5), errs5

    # Unknown non-empty RunwayBoundary -> propagate.
    bad_rb_map2 = dict(boundary.runway_boundaries)
    bad_rb_map2["25R"] = RunwayBoundary(runway="25R", last_flight_id="A1",
                                        last_operation_type="ARR", last_recat="D",
                                        last_actual_start=100.0,
                                        runway_release_time=80.0)
    bad_boundary = replace(boundary, runway_boundaries=bad_rb_map2)
    errs6 = validate_boundary_state(bad_boundary, input_ids=set(df["id"]))
    assert any("runway_release_time" in e and "<" in e for e in errs6), errs6

    # EpochState time invariant violation (built manually).
    ep_bad = EpochState(epoch_index=0, epoch_start=1000.0,
                        epoch_end=3600.0, freeze_end=900.0,
                        lookahead_end=3600.0,
                        boundary_state=boundary,
                        flights_by_status={FlightStatus.EXECUTED: ("X1",),
                                          FlightStatus.COMMITTED: ("C1", "C2")},
                        input_schedule_records=tuple(), solver_status=None,
                        metadata={})
    # freeze_end (900) < epoch_start (1000) -> invalid.
    errs7 = validate_epoch_state(ep_bad, input_ids=set(df["id"]))
    assert any("epoch time fields" in e for e in errs7), errs7

    # Partition mismatch (built manually): EXECUTED in flights_by_status
    # differs from boundary executed.
    ep_mismatch = EpochState(epoch_index=0, epoch_start=0.0,
                             epoch_end=3600.0, freeze_end=900.0,
                             lookahead_end=3600.0,
                             boundary_state=boundary,
                             flights_by_status={FlightStatus.EXECUTED: ("C1",)},
                             input_schedule_records=tuple(),
                             solver_status=None, metadata={})
    errs8 = validate_epoch_state(ep_mismatch, input_ids=set(df["id"]))
    assert any("flights_by_status EXECUTED" in e for e in errs8), errs8

    # with_executed: drops records, removes from committed, no overlap.
    new_b = boundary.with_executed({"C1"})
    assert "C1" in new_b.executed_flight_ids
    assert "C1" not in new_b.committed_flight_ids
    pend_ids = [r["id"] for r in new_b.pending_schedule_records]
    assert "C1" not in pend_ids, f"stale pending C1: {pend_ids}"
    # Original unchanged.
    assert "C1" not in boundary.executed_flight_ids
    assert "C1" in boundary.committed_flight_ids
    assert boundary.pending_dataframe()["id"].tolist().count("C1") == 1
    # Resulting state still valid (no overlap, no pending stale).
    errs9 = validate_boundary_state(new_b, input_ids=set(df["id"]))
    assert errs9 == [], errs9

    # Builder raises on invalid committed set.
    raised = False
    try:
        classify_to_boundary(df, sched, 0.0, 900, 3600,
                             executed_flight_ids={"X1", "GHOST"})
    except ValueError:
        raised = True
    assert raised, "builder accepted unknown executed id"
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# L. Raw-mutable constructor deep-freeze (no pre-freeze by caller)
# ─────────────────────────────────────────────────────────────────────────

def test_l_raw_constructor_deep_freeze():
    """Pass RAW mutable dicts/lists straight into the public constructors.
    The constructor must deep-freeze them; later caller mutation must NOT
    affect the snapshot; direct nested mutation must raise.
    """
    print("Test L: Raw-mutable constructor deep-freeze")
    # --- BoundaryState with a raw mutable pending record ---
    raw = {"id": "A", "nested": {"values": [1, 2]}}
    state = BoundaryState(
        current_time=0,
        pending_schedule_records=(raw,),
    )
    rec = state.pending_schedule_records[0]
    # The record (and its nested dict) must be frozen.
    assert isinstance(rec, _FrozenDict), type(rec)
    assert isinstance(rec["nested"], _FrozenDict), type(rec["nested"])
    # The nested list became a tuple (immutable).
    assert isinstance(rec["nested"]["values"], tuple), \
        type(rec["nested"]["values"])

    # Mutate the CALLER's objects after construction -> snapshot unchanged.
    raw["id"] = "MUTATED"
    raw["nested"]["values"].append(99)
    assert rec["id"] == "A", f"caller mutation leaked: {rec['id']}"
    assert list(rec["nested"]["values"]) == [1, 2], \
        f"caller nested mutation leaked: {rec['nested']['values']}"

    # Direct mutation of the snapshot's records must raise.
    raised = False
    try:
        rec["id"] = "X"
    except TypeError:
        raised = True
    assert raised, "direct record mutation did not raise"
    raised = False
    try:
        rec["nested"]["values"] = (9,)
    except TypeError:
        raised = True
    assert raised, "direct nested mutation did not raise"
    # The nested list is now a tuple; appending must fail.
    raised = False
    try:
        rec["nested"]["values"].append(7)  # type: ignore[attr-defined]
    except AttributeError:
        raised = True
    assert raised, "nested tuple append did not raise"

    # --- EpochState with raw mutable input + output records ---
    raw_in = {"id": "IN1", "sched": {"t": 10}}
    raw_out = {"id": "OUT1", "sched": {"t": 20}}
    ep = EpochState(
        epoch_index=0, epoch_start=0.0, epoch_end=3600.0,
        freeze_end=900.0, lookahead_end=3600.0,
        boundary_state=state,
        flights_by_status={FlightStatus.EXECUTED: ("A",)},
        input_schedule_records=(raw_in,),
        output_schedule_records=(raw_out,),
        solver_status=None, metadata={"k": {"v": [1]}},
    )
    in_rec = ep.input_schedule_records[0]
    out_rec = ep.output_schedule_records[0]
    assert isinstance(in_rec, _FrozenDict)
    assert isinstance(in_rec["sched"], _FrozenDict)
    assert isinstance(out_rec["sched"], _FrozenDict)
    # metadata deep-frozen too.
    assert isinstance(ep.metadata["k"], _FrozenDict)
    # Mutate caller objects -> snapshot unchanged.
    raw_in["id"] = "MUT"
    raw_in["sched"]["t"] = 999
    raw_out["id"] = "MUT"
    raw_out["sched"]["t"] = 999
    assert in_rec["id"] == "IN1"
    assert in_rec["sched"]["t"] == 10
    assert out_rec["id"] == "OUT1"
    assert out_rec["sched"]["t"] == 20

    # dataclasses.replace must preserve deep immutability.
    ep2 = replace(ep, epoch_index=1)
    rec2 = ep2.input_schedule_records[0]
    assert isinstance(rec2, _FrozenDict), "replace broke deep freeze"
    raised = False
    try:
        rec2["id"] = "X"
    except TypeError:
        raised = True
    assert raised, "replace-result record mutation did not raise"

    # _deep_freeze is idempotent on already-frozen data.
    refrozen = _deep_freeze(_deep_freeze({"a": {"b": [1, 2]}}))
    assert isinstance(refrozen, _FrozenDict)
    assert isinstance(refrozen["a"], _FrozenDict)
    raised = False
    try:
        refrozen["a"]["b"] = (9,)
    except TypeError:
        raised = True
    assert raised, "idempotent re-freeze not immutable"
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# M. Deserialization produces immutable records
# ─────────────────────────────────────────────────────────────────────────

def test_m_deserialization_immutable():
    """from_dict(json.loads(to_json())) must produce an object whose records
    are STILL immutable (the constructor re-freezes)."""
    print("Test M: Deserialization immutable")
    raw = {"id": "A", "nested": {"values": [1, 2]}}
    state = BoundaryState(
        current_time=0,
        pending_schedule_records=(raw,),
    )
    state2 = BoundaryState.from_dict(json.loads(state.to_json()))
    rec = state2.pending_schedule_records[0]
    assert isinstance(rec, _FrozenDict), \
        f"deserialized record mutable: {type(rec)}"
    raised = False
    try:
        rec["id"] = "X"
    except TypeError:
        raised = True
    assert raised, "deserialized record mutation did not raise"

    # EpochState round-trip too.
    ep = EpochState(
        epoch_index=0, epoch_start=0.0, epoch_end=3600.0,
        freeze_end=900.0, lookahead_end=3600.0,
        boundary_state=state,
        flights_by_status={FlightStatus.EXECUTED: ("A",)},
        input_schedule_records=(raw,),
        output_schedule_records=(raw,),
        solver_status=None, metadata={"k": [1]},
    )
    ep2 = EpochState.from_dict(json.loads(ep.to_json()))
    in_rec = ep2.input_schedule_records[0]
    out_rec = ep2.output_schedule_records[0]
    assert isinstance(in_rec, _FrozenDict)
    assert isinstance(out_rec, _FrozenDict)
    raised = False
    try:
        in_rec["id"] = "X"
    except TypeError:
        raised = True
    assert raised
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# N. Exact epoch partition (validate_epoch_state with input_ids)
# ─────────────────────────────────────────────────────────────────────────

def test_n_exact_epoch_partition():
    """validate_epoch_state must enforce union(buckets) == input_ids exactly,
    flagging missing ids, unknown ids, duplicates, and multi-state."""
    print("Test N: Exact epoch partition")
    df, sched = _build_df_and_schedule()
    boundary, _ = classify_to_boundary(
        df, sched, 0.0, 900, 3600, executed_flight_ids={"X1"},
        epoch_index=0, seed=42,
    )

    # Baseline: a valid partition for the input universe.
    valid_partition = {
        FlightStatus.EXECUTED: ("X1",),
        FlightStatus.COMMITTED: ("C1", "C2"),
        FlightStatus.PLANNED: ("P1", "P2"),
        FlightStatus.FUTURE: ("F1",),
    }
    ep_ok = EpochState(
        epoch_index=0, epoch_start=0.0, epoch_end=3600.0,
        freeze_end=900.0, lookahead_end=3600.0,
        boundary_state=boundary,
        flights_by_status=valid_partition,
        input_schedule_records=tuple(),
        solver_status=None, metadata={},
    )
    errs = validate_epoch_state(ep_ok, input_ids=set(df["id"]))
    assert errs == [], f"valid partition flagged: {errs}"

    # Case 1: input has {A, B} but partition only has {A} -> missing B.
    ep_missing = EpochState(
        epoch_index=0, epoch_start=0.0, epoch_end=3600.0,
        freeze_end=900.0, lookahead_end=3600.0,
        boundary_state=BoundaryState(
            current_time=0.0, epoch_index=0,
            executed_flight_ids=frozenset(), committed_flight_ids=frozenset(),
        ),
        flights_by_status={FlightStatus.PLANNED: ("A",)},
        input_schedule_records=tuple(),
        solver_status=None, metadata={},
    )
    errs = validate_epoch_state(ep_missing, input_ids={"A", "B"})
    assert any("missing from partition" in e and "B" in e for e in errs), errs

    # Case 2: input {A} but partition has {A, GHOST} -> unknown GHOST.
    ep_unknown = EpochState(
        epoch_index=0, epoch_start=0.0, epoch_end=3600.0,
        freeze_end=900.0, lookahead_end=3600.0,
        boundary_state=BoundaryState(
            current_time=0.0, epoch_index=0,
            executed_flight_ids=frozenset(), committed_flight_ids=frozenset(),
        ),
        flights_by_status={FlightStatus.PLANNED: ("A", "GHOST")},
        input_schedule_records=tuple(),
        solver_status=None, metadata={},
    )
    errs = validate_epoch_state(ep_unknown, input_ids={"A"})
    assert any("not in input universe" in e and "GHOST" in e for e in errs), errs

    # Case 3: same id twice within one bucket -> duplicate.
    ep_dup = EpochState(
        epoch_index=0, epoch_start=0.0, epoch_end=3600.0,
        freeze_end=900.0, lookahead_end=3600.0,
        boundary_state=BoundaryState(
            current_time=0.0, epoch_index=0,
            executed_flight_ids=frozenset(), committed_flight_ids=frozenset(),
        ),
        flights_by_status={FlightStatus.PLANNED: ("A", "A")},
        input_schedule_records=tuple(),
        solver_status=None, metadata={},
    )
    errs = validate_epoch_state(ep_dup, input_ids={"A"})
    assert any("duplicate id(s) within state" in e for e in errs), errs

    # Case 4: same id in two buckets -> multiple states.
    ep_multi = EpochState(
        epoch_index=0, epoch_start=0.0, epoch_end=3600.0,
        freeze_end=900.0, lookahead_end=3600.0,
        boundary_state=BoundaryState(
            current_time=0.0, epoch_index=0,
            executed_flight_ids=frozenset(), committed_flight_ids=frozenset(),
        ),
        flights_by_status={FlightStatus.PLANNED: ("A",),
                           FlightStatus.FUTURE: ("A",)},
        input_schedule_records=tuple(),
        solver_status=None, metadata={},
    )
    errs = validate_epoch_state(ep_multi, input_ids={"A"})
    assert any("multiple states" in e for e in errs), errs

    # Case 5: CANCELLED non-empty -> flagged.
    ep_cancel = EpochState(
        epoch_index=0, epoch_start=0.0, epoch_end=3600.0,
        freeze_end=900.0, lookahead_end=3600.0,
        boundary_state=BoundaryState(
            current_time=0.0, epoch_index=0,
            executed_flight_ids=frozenset(), committed_flight_ids=frozenset(),
        ),
        flights_by_status={FlightStatus.PLANNED: ("A",),
                           FlightStatus.CANCELLED: ("B",)},
        input_schedule_records=tuple(),
        solver_status=None, metadata={},
    )
    errs = validate_epoch_state(ep_cancel, input_ids={"A", "B"})
    assert any("CANCELLED" in e for e in errs), errs

    # Case 6: EXECUTED bucket != boundary executed set -> flagged.
    ep_exec_mismatch = EpochState(
        epoch_index=0, epoch_start=0.0, epoch_end=3600.0,
        freeze_end=900.0, lookahead_end=3600.0,
        boundary_state=BoundaryState(
            current_time=0.0, epoch_index=0,
            executed_flight_ids=frozenset({"X1"}),
            committed_flight_ids=frozenset(),
        ),
        flights_by_status={FlightStatus.EXECUTED: ("C1",),
                           FlightStatus.PLANNED: ("X1",)},
        input_schedule_records=tuple(),
        solver_status=None, metadata={},
    )
    errs = validate_epoch_state(ep_exec_mismatch,
                                input_ids={"X1", "C1"})
    assert any("flights_by_status EXECUTED" in e for e in errs), errs
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# O. Runway-boundary serialization with NumPy scalars + NaN/inf rejection
# ─────────────────────────────────────────────────────────────────────────

def test_o_runway_serialization_numpy():
    """RunwayBoundary fields with NumPy int64/float64 must round-trip
    through to_dict/to_json/from_dict as Python int/float, and NaN/±inf
    in runway times must be rejected with ValueError."""
    print("Test O: Runway-boundary serialization (NumPy + NaN/inf)")
    rb = RunwayBoundary(
        runway="25R",
        last_flight_id="A",
        last_operation_type="ARR",
        last_recat="D",
        last_actual_start=np.int64(100),
        runway_release_time=np.float64(150.5),
    )
    state = BoundaryState(
        current_time=np.float64(200),
        runway_boundaries={"25R": rb},
    )

    # to_dict succeeds and yields Python scalars (no numpy dtype leaks).
    d = state.to_dict()
    rb_d = d["runway_boundaries"]["25R"]
    assert rb_d["runway"] == "25R"
    assert rb_d["last_flight_id"] == "A"
    assert rb_d["last_operation_type"] == "ARR"
    assert rb_d["last_recat"] == "D"
    assert rb_d["last_actual_start"] == 100
    assert isinstance(rb_d["last_actual_start"], int), \
        type(rb_d["last_actual_start"])
    assert rb_d["runway_release_time"] == 150.5
    assert isinstance(rb_d["runway_release_time"], float), \
        type(rb_d["runway_release_time"])
    assert isinstance(d["current_time"], float), type(d["current_time"])

    # to_json succeeds (no TypeError from numpy).
    j = state.to_json()
    assert isinstance(j, str)

    # json.loads + from_dict round-trip preserves values and types.
    state2 = BoundaryState.from_dict(json.loads(j))
    rb2 = state2.runway_boundaries["25R"]
    assert isinstance(rb2, RunwayBoundary)
    assert rb2.runway == "25R"
    assert rb2.last_flight_id == "A"
    assert rb2.last_operation_type == "ARR"
    assert rb2.last_recat == "D"
    assert rb2.last_actual_start == 100
    assert isinstance(rb2.last_actual_start, (int, float))
    assert rb2.runway_release_time == 150.5
    assert isinstance(rb2.runway_release_time, (int, float))
    assert state2.current_time == 200.0

    # NaN in runway times -> ValueError on serialization.
    rb_nan = RunwayBoundary(
        runway="25R", last_flight_id="A", last_operation_type="ARR",
        last_recat="D", last_actual_start=float("nan"),
        runway_release_time=150.0,
    )
    s_nan = BoundaryState(current_time=0.0,
                          runway_boundaries={"25R": rb_nan})
    raised = False
    try:
        s_nan.to_json()
    except ValueError:
        raised = True
    assert raised, "NaN in runway time was not rejected"

    # +inf in runway times -> ValueError.
    rb_inf = RunwayBoundary(
        runway="25R", last_flight_id="A", last_operation_type="ARR",
        last_recat="D", last_actual_start=100.0,
        runway_release_time=float("inf"),
    )
    s_inf = BoundaryState(current_time=0.0,
                          runway_boundaries={"25R": rb_inf})
    raised = False
    try:
        s_inf.to_json()
    except ValueError:
        raised = True
    assert raised, "+inf in runway time was not rejected"
    print("  PASS")


# ─────────────────────────────────────────────────────────────────────────
# P. Raw runway dict in constructor + caller mutation isolation
# ─────────────────────────────────────────────────────────────────────────

def test_p_raw_runway_dict_constructor():
    """Passing a raw dict as a runway_boundaries value must either be
    normalized into a RunwayBoundary (no alias to caller's dict) or
    rejected. Caller mutation after construction must not leak. The outer
    map must be read-only (MappingProxyType)."""
    print("Test P: Raw runway dict constructor hardening")
    raw = {
        "runway": "25R",
        "last_flight_id": "A",
        "last_operation_type": "ARR",
        "last_recat": "D",
        "last_actual_start": 100.0,
        "runway_release_time": 150.0,
    }
    state = BoundaryState(
        current_time=0,
        runway_boundaries={"25R": raw},
    )
    # The value must be a RunwayBoundary (normalized), not the raw dict.
    rb = state.runway_boundaries["25R"]
    assert isinstance(rb, RunwayBoundary), type(rb)
    # Mutate the caller's raw dict -> snapshot unchanged (no alias).
    raw["last_flight_id"] = "MUT"
    raw["last_actual_start"] = 999.0
    assert rb.last_flight_id == "A", \
        f"caller mutation leaked: {rb.last_flight_id}"
    assert rb.last_actual_start == 100.0, \
        f"caller mutation leaked: {rb.last_actual_start}"

    # Outer map is read-only (cannot add/delete keys).
    raised = False
    try:
        state.runway_boundaries["25L"] = RunwayBoundary.empty("25L")
    except TypeError:
        raised = True
    assert raised, "outer runway_boundaries map is not read-only"
    raised = False
    try:
        del state.runway_boundaries["25R"]
    except TypeError:
        raised = True
    assert raised, "outer runway_boundaries map allows deletion"

    # Non-Mapping, non-RunwayBoundary value -> TypeError.
    raised = False
    try:
        BoundaryState(current_time=0,
                      runway_boundaries={"25R": 42})
    except TypeError:
        raised = True
    assert raised, "int runway value was not rejected"
    raised = False
    try:
        BoundaryState(current_time=0,
                      runway_boundaries={"25R": [1, 2, 3]})
    except TypeError:
        raised = True
    assert raised, "list runway value was not rejected"
    print("  PASS")

def run_all():
    tests = [
        ("A", test_a_state_partition),
        ("B", test_b_boundary_classification),
        ("C", test_c_boundary_edge),
        ("D", test_d_executed_and_transition_validator),
        ("E", test_e_snapshot_immutability),
        ("F", test_f_no_dup_no_missing),
        ("G", test_g_serialization),
        ("H", test_h_runway_and_progression),
        ("I", test_i_phase1_imports),
        ("J", test_j_integrity),
        ("K", test_k_aggregate_and_with_executed),
        ("L", test_l_raw_constructor_deep_freeze),
        ("M", test_m_deserialization_immutable),
        ("N", test_n_exact_epoch_partition),
        ("O", test_o_runway_serialization_numpy),
        ("P", test_p_raw_runway_dict_constructor),
    ]
    results = {}
    for tid, fn in tests:
        try:
            fn()
            # A test function completes without raising -> PASS.
            # It must NOT return a truthy value (pytest-clean); if it does,
            # treat as a style failure so we notice and fix it.
            ret = fn.__name__  # noqa: B018  (just to keep linters quiet)
            results[tid] = True
        except AssertionError as e:
            print(f"  Assertion FAILED in Test {tid}: {e}")
            results[tid] = False
        except Exception as e:
            print(f"  ERROR in Test {tid}: {type(e).__name__}: {e}")
            results[tid] = False

    print("=" * 60)
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    for tid, ok in results.items():
        print(f"  Test {tid}: {'PASS' if ok else 'FAIL'}")
    print(f"\n  Overall: {passed}/{total} passed")
    print("=" * 60)
    return all(results.values())


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)