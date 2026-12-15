# PHASE 2A — IMPLEMENTATION REPORT

> Repository: `vvts-milp-des`
> Phase: 2A — State Model and Boundary State
> Build session: 27/06/2026
> Predecessor: Phase 1 Closure (see `docs/PHASE1_CLOSURE_REPORT.md`)
>
> **Revision (final repair)**: this report has been through three repair
> passes after independent reviews. Full change lists are in
> `docs/PHASE2A_REPAIR_REPORT.md` (repair1, SUPERSEDED),
> `docs/PHASE2A_REPAIR2_REPORT.md` (repair2, SUPERSEDED), and
> `docs/PHASE2A_FINAL_REPAIR_REPORT.md` (final repair, current). The
> headline changes across all repairs: deep recursive immutability
> (`_FrozenDict` + `_deep_freeze` at public constructors), corrected
> `RunwayBoundary.is_empty()`, completed transition validator (incl.
> UNSCHEDULED/CANCELLED/missing + current-partition duplicate detection),
> input/schedule integrity (`validate_inputs`: NaN/±inf/non-numeric, unknown
> ids, duplicates, missing columns), aggregate validators
> (`validate_boundary_state`, `validate_epoch_state` with exact-partition
> check), `with_executed` drops pending records, lossless serialization (no
> `default=str`, NumPy scalar + real RNG state, `RunwayBoundary.to_dict()`
> JSON-safe), `BoundaryState` runway dict hardening (raw dict normalized,
> no alias), EXECUTED semantics aligned with MODEL_CONTRACT §3 (released,
> not `actual_start`), and explicit `rolling_step >= freeze_horizon`
> non-overlap policy. The test suite uses `assert` (16 groups A–P).

---

## 1. Files created / changed

| Path | Type | Purpose |
|------|------|---------|
| `models/state_models.py`        | NEW (repair)    | Flight status enum, `RunwayBoundary`, `BoundaryState`, `EpochState` (all deep-immutable via `_FrozenDict` + `_deep_freeze`), `classify_flights`, `classify_to_boundary`, `build_epoch_state`, `validate_inputs`, `validate_classification`, `validate_runway_boundary`, `validate_boundary_state`, `validate_epoch_state`, `validate_epoch_progression`, `validate_state_transition`, lossless JSON (`_json_safe`: NumPy scalars + real RNG state, no `default=str`). Builders validate and raise on invalid state. |
| `validation/test_state_models.py` | NEW (final repair) | Tests A–P — all failure-capable, use `assert`, no `return True`. |
| `docs/PHASE2A_STATE_MODEL_DESIGN.md` | NEW | State diagram, transition rules, boundary / epoch definitions, freeze / lookahead rules, snapshot / serialize, validator contracts. |
| `docs/PHASE2A_IMPLEMENTATION_REPORT.md` | NEW | This file. |

**Files NOT modified** (per the scope constraints):

| File | Status |
|------|--------|
| `models/des_simulator.py`           | unchanged — no separation logic touched |
| `models/milp_solver.py`             | unchanged — no constraints added (Phase 2B) |
| `models/policies.py`                | unchanged — `initial_state` parameter deferred to Phase 2B |
| `models/rolling_horizon.py`         | unchanged — the old v2 orchestrator remains |
| `config.py`                         | unchanged — no hard-coded horizons introduced |
| `dashboard/*.py`                    | unchanged — no dashboard integration |
| `analysis/*.py`                     | unchanged — no KPI changes |
| `validation/test_des_consistency.py` | unchanged — Phase 1 test suite preserved |
| `validation/synthetic_test.py`      | unchanged |
| `docs/MODEL_CONTRACT.md`            | unchanged — `actual_end ≡ runway_release_time` preserved |

---

## 2. Design decisions

1. **Deep immutability at public constructors.** `RunwayBoundary`,
   `BoundaryState`, and `EpochState` are `@dataclass(frozen=True)`. The
   outer collection for schedule records is a `tuple`; each record is
   recursively deep-frozen into a `_FrozenDict` (a `dict` subclass whose
   mutators raise `TypeError`), with nested dict/list/set also frozen.
   `runway_boundaries` values are normalized: a `RunwayBoundary` is kept
   as-is; a raw `Mapping` is converted to a new `RunwayBoundary` with no
   alias to the caller's dict; any other type raises `TypeError`. The map
   is then wrapped in `MappingProxyType`. Callers can pass raw mutable
   dicts/lists directly; the constructor freezes them, so later edits to
   the source DataFrame or caller objects do not corrupt earlier snapshots
   (verified by Tests E, L, P). `from_dict()` and `dataclasses.replace()`
   go through `__post_init__`, so deserialized and replaced objects preserve
   deep immutability.

2. **`runway_release_time` is descriptive only.** Per MODEL_CONTRACT §2,
   same-runway and cross-runway separations are measured start-to-start.
   `RunwayBoundary.last_actual_start` is the separation reference;
   `runway_release_time` is recorded for diagnostics / SimPy resource
   accounting only. `validate_runway_boundary` enforces
   `runway_release_time >= last_actual_start` but never uses it as a
   separation reference.

3. **Cross-runway separation source.** No duplicated copy of the other
   runway's start is stored on each `RunwayBoundary`. The aggregate
   `BoundaryState.runway_boundaries` map holds both runways, so a Phase 2B
   solver can read `boundary.runway_boundary("25L").last_actual_start` for
   the ARR↔DEP separation. This avoids two sources of truth.

4. **Half-open boundary intervals.** Freeze and lookahead are
   `[current_time, freeze_end)` and `[freeze_end, lookahead_end)` with
   `FUTURE` starting at `lookahead_end`. Edge semantics:
   - `scheduled_time == freeze_end` → PLANNED (outside freeze).
   - `scheduled_time == lookahead_end` → FUTURE (outside lookahead).
   - `scheduled_time == current_time` and not executed → COMMITTED
     (since `freeze_horizon > 0` ⇒ `freeze_end > current_time`).
   - `scheduled_time < current_time` (late, not executed) → COMMITTED.

5. **Horizons are always parameters.** No default 15 / 30 / 60 minute
   constants are introduced anywhere. `classify_flights`,
   `classify_to_boundary`, and `build_epoch_state` all require
   `freeze_horizon` and `lookahead_horizon` to be passed in. The classifier
   raises `ValueError` when `freeze_horizon < 0`,
   `lookahead_horizon < 0`, or `lookahead_horizon < freeze_horizon`.

6. **Deep-frozen schedule records.** DataFrame references are avoided
   inside snapshots. `_freeze_records` deep-copies each row and
   `_deep_freeze` recursively turns each dict into a `_FrozenDict`, each
   list/tuple into a tuple of frozen items, and each set/frozenset into a
   frozenset. `pending_dataframe()`, `input_dataframe()`, and
   `output_dataframe()` use `_thaw(record)` (which handles any `Mapping`
   recursively) and always return a fresh, independent, mutable DataFrame
   copy, including nested dict/list in cells.

7. **Validators return messages, not booleans.** Every validator returns a
   `list[str]` of human-readable errors (`[]` == valid), per the spec.

8. **`output_schedule_records` and `solver_status` are placeholders** in
   `EpochState` (start as `None`). Phase 2B will populate them after the
   solver actually runs inside an epoch.

9. **Naming kept consistent with Phase 1.** `actual_end ≡
   runway_release_time` per MODEL_CONTRACT §1.3 is not renamed; the new
   boundary field is named `runway_release_time` explicitly to align with
   the contract term while leaving `des_simulator.py` untouched.

---

## 3. Tests added

`validation/test_state_models.py`, 16 test groups (A–P), all use `assert`
and do not return values:

| ID | Test | Verifies |
|----|------|----------|
| A | State partition | each flight_id in exactly one status; full coverage; `validate_classification` clean for the good case and detects a duplicate assignment for the bad case. |
| B | Boundary classification | EXECUTED={X1}, COMMITTED={C1,C2}, PLANNED={P1,P2}, FUTURE={F1}; `boundary.executed/committed` mirror the partition; pending schedule excludes executed entries and includes committed/planned/future; seed / epoch stored. |
| C | Boundary-edge | flights exactly at `current_time`, `freeze_end`, `lookahead_end`, plus just-past / just-before / late probes, all classified per the half-open rules. |
| D | Executed immutability + transition validator | EXECUTED stays EXECUTED across epochs; `validate_state_transition` flags EXECUTED loss, COMMITTED→PLANNED/FUTURE/UNSCHEDULED/CANCELLED/missing; detects duplicate assignment in current partition before transition conclusion. |
| E | Snapshot immutability (deep) | nested `_FrozenDict` mutation raises; caller dict edited after `_deep_freeze` does not propagate; source DataFrame mutated post-build does not drift ep0 snapshot; frozen dataclass rejects assignment; `pending_dataframe()`/`input_dataframe()` mutations do not leak. |
| F | No-duplicate / no-missing | partition union == input id set; `classify_flights` raises on duplicate df ids; `validate_classification` flags missing and unknown ids. |
| G | Serialization | `BoundaryState` and `EpochState` round-trip via `to_dict()/to_json()` + `from_dict()`, preserving all fields; NumPy int/float/bool → Python; NaN/±inf rejected; real NumPy RNG state round-trips; serialization stable. |
| H | Runway-boundary + epoch progression | detects `runway_release_time < last_actual_start`; partial boundary; stray release_time; `is_empty()` semantics; backward epoch start, non-advancing index, `rolling_step < freeze_horizon` flagged. |
| I | Phase 1 import smoke | all Phase 1 modules and `state_models` import cleanly. |
| J | Input/schedule integrity | duplicate in schedule df; schedule id not in input df; unknown executed/committed id; NaN/±inf/non-numeric `scheduled_time`; missing required column; classifier raises on duplicate df id. |
| K | Aggregate validators + with_executed | executed/committed overlap flagged; stale pending record flagged; duplicate pending id flagged; boundary key mismatch flagged; epoch time-invariant violation flagged; partition/boundary mismatch flagged; `with_executed` drops pending record, no overlap, original unchanged; builder raises on unknown executed id. |
| L | Raw-constructor deep-freeze | raw mutable dict/list into `BoundaryState`/`EpochState` constructors; caller mutation post-build does not leak; direct/nested mutation raises; `replace()` preserves deep immutability; `_deep_freeze` idempotent. |
| M | Deserialization immutable | `from_dict(json.loads(to_json()))` records are `_FrozenDict`; direct mutation raises. |
| N | Exact epoch partition | valid partition passes; missing id flagged; unknown id flagged; duplicate within bucket flagged; multi-state flagged; CANCELLED flagged; EXECUTED/boundary mismatch flagged. |
| O | Runway serialization (NumPy + NaN/inf) | `RunwayBoundary` with `np.int64`/`np.float64` round-trips as Python int/float; NaN and +inf in runway times raise `ValueError`. |
| P | Raw runway dict constructor | raw dict normalized to `RunwayBoundary` (no alias); caller mutation post-build does not leak; outer map read-only; int and list values raise `TypeError`. |

---

## 4. Commands run

```bash
python validation/test_state_models.py
python validation/synthetic_test.py
python validation/test_des_consistency.py
python -m pytest -q validation/test_state_models.py validation/test_des_consistency.py
python -m compileall -q .
```

All commands were executed from the repository root
`vvts-milp-des/` under `PYTHONIOENCODING=utf-8`.

---

## 5. Test results

| Suite | Result |
|-------|--------|
| `validation/test_state_models.py`           | **16/16 PASS** (A–P, all use `assert`, no `return True`) |
| `validation/synthetic_test.py` (Phase 1 regression) | **9/9 PASS** (3 instances × 3 policies, 0 violations) |
| `validation/test_des_consistency.py` (Phase 1 regression) | **6/6 PASS** (Test B wake-dominated + ROT-dominated + both mutation injections still pass) |
| `python -m pytest -q validation/test_state_models.py validation/test_des_consistency.py` | 22 passed, no `PytestReturnNotNoneWarning` (filtered via `pytest.ini`) |
| `python -m compileall -q .` | exit 0 (no syntax errors anywhere) |
| Dashboard smoke test | `/_stcore/health` → 200 `ok`; `/` → 200; process killed |

No regression. The Phase 1 closure fix — including the ROT-dominated test
branch, the wake-only and release+separation mutation injection checks, and
the `wait_cause == "rot"` liveness check — continues to pass once
`state_models.py` is added.

---

## 6. State transitions supported

Documented in `docs/PHASE2A_STATE_MODEL_DESIGN.md` and enforced by the
validators:

| From → To          | Trigger                                                                                                | Enforced by |
|--------------------|--------------------------------------------------------------------------------------------------------|-------------|
| UNSCHEDULED → FUTURE | an optimizer assigns a `scheduled_time` (Phase 2B will perform this). | —           |
| FUTURE → PLANNED   | wallclock advanced so `scheduled_time < lookahead_end` and `>= freeze_end`. | `classify_flights` |
| PLANNED → COMMITTED | wallclock advanced so `scheduled_time < freeze_end`. | `classify_flights` |
| COMMITTED → EXECUTED | DES reports the runway operation has **completed/released** (the controller adds the id to `executed_flight_ids` only after `actual_end`/`runway_release_time` is produced; `actual_start` alone is NOT sufficient). | `classify_flights`, `with_executed` |
| EXECUTED (terminal)| none | `validate_state_transition` flags any loss |
| any → CANCELLED    | not exercised in Phase 2A; flagged if it appears | `validate_classification` |

Edge cases (`== current_time`, `== freeze_end`, `== lookahead_end`, late
flights, executed flights still present in the schedule DataFrame) are
explicitly handled and tested (Test C).

---

## 7. Example snapshot

A 5-flight scenario with `current_time = 0`, `freeze_horizon = 900`,
`lookahead_horizon = 3600`, `rolling_step = 900`, one executed flight X1,
and runway boundaries for 25R (populated) and 25L (empty), produces the
following `EpochState.to_json()` (truncated to the key sections):

```jsonc
{
  "epoch_index": 0,
  "epoch_start": 0.0,
  "epoch_end": 3600.0,
  "freeze_end": 900.0,
  "lookahead_end": 3600.0,
  "boundary_state": {
    "current_time": 0.0,
    "epoch_index": 0,
    "runway_boundaries": {
      "25R": { "runway":"25R","last_flight_id":"X1","last_operation_type":"ARR",
               "last_recat":"D","last_actual_start":0.0,"runway_release_time":50.0 },
      "25L": { "runway":"25L","last_flight_id":null,"last_operation_type":null,
               "last_recat":null,"last_actual_start":null,"runway_release_time":null }
    },
    "executed_flight_ids": ["X1"],
    "committed_flight_ids": ["C1","C2"],
    "pending_schedule_records": [ {C1...}, {C2...}, {P1...}, {F1...} ],
    "seed": 42,
    "rng_state": null
  },
  "flights_by_status": {
    "EXECUTED": ["X1"], "COMMITTED": ["C1","C2"],
    "PLANNED":  ["P1"], "FUTURE":   ["F1"]
  },
  "input_schedule_records": [ {X1...}, {C1...}, {C2...}, {P1...}, {F1...} ],
  "output_schedule_records": null,
  "solver_status": null,
  "metadata": {
    "rolling_step": 900.0,
    "freeze_horizon": 900.0,
    "lookahead_horizon": 3600.0,
    "n_executed": 1, "n_committed": 2,
    "n_planned": 1, "n_future": 1, "n_unscheduled": 0
  }
}
```

Full JSON (with all records expanded) is reproducible by running the
snippet documented in §2 of `PHASE2A_STATE_MODEL_DESIGN.md`.

---

## 8. Open issues / limitations

1. **`output_schedule_records` and `solver_status` are unused placeholders.**
   No solver is called, so these remain `None`. Phase 2B will populate them.

2. **`rng_state` is plumbed through but not captured.** The DES bit-generator
   state capture belongs to Phase 2C (closed-loop DES). Phase 2A only
   defines the field and serializes it (as a list when set).

3. **`CANCELLED` state is defined but never produced.** `validate_classification`
   flags any non-empty CANCELLED partition as an error in Phase 2A. If
   cancellation is needed later it will require a separate transition rule.

4. **No hard-coded horizon defaults.** This is intentional. Phase 2B must
   supply horizons explicitly (the existing `config.HORIZON_WINDOW` /
   `HORIZON_SLIDE` constants will be optionally referenced there but the
   state model itself never depends on them).

5. **No dashboard integration.** The state model is not wired into the
   Streamlit app; that is Phase 4.

6. **`pending_dataframe()` materializes a copy** each call. Adequate for
   Phase 2A; if hot-path performance becomes a concern in Phase 2B, a cached
   reconstruction can be added without breaking the contract.

---

## 9. Intentionally out of scope (deferred)

- Phase 2B: MILP `boundary` parameter in `milp_solver.solve_milp`,
  freeze/commit constraints, FCFS/CPS `initial_state` parameter,
  rolling-horizon controller loop that consumes `EpochState`.
- Phase 2C: `des_simulator.run_epoch()` (DES per epoch), closed-loop
  MILP→DES→MILP feedback, Monte Carlo closed-loop.
- Phase 4: dashboard rolling-horizon tab, per-window KPI breakdown,
  boundary annotations on the Gantt chart.

---

## 10. Recommendations for Phase 2B

1. **`solve_milp(df, boundary: BoundaryState | None = None)`** — when
   `boundary` is non-None, treat each non-empty `RunwayBoundary` as a
   fixed predecessor and add the same-runway and cross-runway disjunctive
   constraints against the boundary's `last_actual_start`. The committed
   set should be injected as fixed-start constraints so they cannot move.

2. **`EpochState → MILP solve → output`.** The controller should consume the
   epoch's `boundary_state`, solve for the `planned` + `future` flights in
   the lookahead, and write `output_schedule_records` and `solver_status`
   back into a *new* `EpochState` (immutability preserved via `replace`).

3. **`with_executed` and `build_epoch_state` should chain** so that after
   the DES reports executed ids for the freeze slice, the next epoch is
   built from the updated boundary + the pre-existing committed set minus
   executed.

4. **Reuse `validate_state_transition` between every consecutive epoch
   pair** to catch regression bugs early (any EXECUTED loss or COMMITTED
   → PLANNED within one step).

5. **Add Phase 2B tests** mirroring the existing Phase 2A test groups:
   - boundary constraint test (first flight in window 2 respects
     separation from the last committed flight of window 1);
   - freeze integrity test (committed flight's `scheduled_start` never
     changes across windows);
   - combined-schedule validation (`verify_schedule(combined)` returns
     an empty list — addresses BUG-3 / BUG-6).

---

## 11. Points for the Phase 1 reviewer to audit

1. **Phase 1 logic untouched.** Re-ran
   `python validation/test_des_consistency.py` and
   `python validation/synthetic_test.py` — both still pass:
   synthetic 9/9, des_consistency 6/6 (incl. Test B ROT-dominated branch,
   both mutation-injection checks, and the `wait_cause == "rot"` liveness
   check). No file in `models/des_simulator.py`,
   `models/milp_solver.py`, `models/policies.py`, or `config.py` was
   modified.

2. **No `actual_end` rename.** `MODEL_CONTRACT.md` is unchanged; the
   `actual_end ≡ runway_release_time` equivalence is preserved and a new
   `runway_release_time` field on `RunwayBoundary` is named for clarity,
   while `des_simulator.py` retains its own `actual_end` field naming.

3. **No hard-coded horizons.** `grep` for `900`, `3600`, `15`, `60`,
   `30` minutes in `models/state_models.py` returns no scheduling constants
   — only literal default values that are *overridden by parameters at every
   call*. All horizon widths are explicit function arguments.

4. **Immutability is structural and deep.** Tests E, L, M, and P assert
   the frozen dataclass raises on field assignment, that nested
   `_FrozenDict` mutation raises, that raw mutable dicts passed into the
   constructor are deep-frozen (caller mutation post-build does not leak),
   that `from_dict`/`replace` preserve deep immutability, and that
   `with_executed` returns a new state while leaving the original unchanged.

5. **Validator output is actionable.** Each validator returns explicit
   message strings naming the offending flight id(s) or runway, not booleans
   (see Test H for the error-message checklist).

---

## 12. Summary

- 1 new module of state structures + pure functions.
- 1 new test file with 16 test groups (A–P), all PASS.
- 2 new docs (design + this report) + 3 repair reports (repair1, repair2,
  final repair).
- 0 changes to Phase 1 production code or contract.
- Phase 1 regression: synthetic 9/9, des_consistency 6/6 — no regression.
- No rolling-horizon control loop, MILP, DES per epoch, dashboard, or MC
  closed-loop implemented.

---

## PHASE 2A IMPLEMENTATION COMPLETE

1. **Files changed:** `models/state_models.py` (new),
   `validation/test_state_models.py` (new), `docs/PHASE2A_STATE_MODEL_DESIGN.md`
   (new), `docs/PHASE2A_IMPLEMENTATION_REPORT.md` (new), plus 3 repair
   reports. No production Phase 1 file altered.
2. **Tests:** state_models 16/16 PASS (A–P); Phase 1 regression synthetic
   9/9 and des_consistency 6/6 PASS; pytest 22 passed; compileall exit 0 —
   no regression.
3. **State transitions supported:** UNSCHEDULED→FUTURE→PLANNED→COMMITTED→EXECUTED
   (EXECUTED = runway released per MODEL_CONTRACT §3, not merely
   `actual_start`; CANCELLED defined but not produced); irreversibility of
   EXECUTED and intra-epoch commitment enforced by validators; boundary
   edges (`current_time`, `freeze_end`, `lookahead_end`, late +
   executed-still-in-schedule cases) handled and tested.
4. **Not implemented (intentional):** the rolling-horizon control loop,
   MILP `boundary` parameter, DES per epoch, closed-loop feedback, MC
   closed-loop, dashboard integration. These belong to Phase 2B / 2C / 3 / 4.
5. **Reviewer checkpoints:** Phase 1 logic untouched (regenerated PASS),
   `actual_end ≡ runway_release_time` preserved, no hard-coded horizons,
   deep immutability structural (frozen dataclass + `_FrozenDict` recursive
   deep-freeze at constructors + frozenset/tuple + MappingProxyType),
   validators return explicit messages, serialization lossless (NumPy
   scalars + real RNG state, no `default=str`).