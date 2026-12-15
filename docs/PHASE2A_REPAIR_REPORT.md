# PHASE 2A — REPAIR REPORT

> Repository: `vvts-milp-des`
> Phase: 2A — repair pass after the Phase 2A independent review
> Review verdict at start: **FAIL**
> Date: 27/06/2026
> Scope: fix Phase 2A only. **No Phase 2B, no rolling controller, no DES per
> epoch, no closed-loop, no dashboard rolling horizon, no Phase 1 logic
> changes.**
>
> **Note (repair2)**: a second repair pass addressed residual findings
> (constructor deep-freeze, recursive thaw, exact-partition validator,
> rolling-step policy, raw-constructor counter-tests). See
> `docs/PHASE2A_REPAIR2_REPORT.md`. The constructor deep-freeze claim was
> NOT verified by a raw-mutable-dict test in this first pass; it is now
> verified by Test L in the repair2 pass.
>
> **Note (final repair)**: a third narrow repair addressed
> `RunwayBoundary.to_dict()` JSON-safety and `BoundaryState` runway dict
> hardening. See `docs/PHASE2A_FINAL_REPAIR_REPORT.md`. **The test counts in
> this report (11/11) are SUPERSEDED** — the current acceptance count is
> 16/16 (A–P) after the final repair. This file is kept as history only.

---

## 1. Findings from the independent review and how each was addressed

### Finding 1 — Deep immutability (FAIL)
Snapshot dicts/lists were mutable, so direct nested mutation or later
caller-side mutation of constructor inputs could change a "snapshot".

**Fix** (`models/state_models.py`):
- Added `_FrozenDict` (a `dict` subclass whose `__setitem__`,
  `__delitem__`, `pop`, `popitem`, `clear`, `update`, `setdefault` all
  raise `TypeError`).
- Added `_deep_freeze(v)` that recursively turns dicts into `_FrozenDict`,
  lists/tuples into tuples of frozen items, sets/frozensets into frozensets,
  and NumPy scalars into Python scalars.
- `BoundaryState.__post_init__` and `EpochState.__post_init__` deep-freeze
  `pending_schedule_records`, `input_schedule_records`,
  `output_schedule_records`, and `metadata` (and `rng_state`).
- `pending_dataframe()`, `input_dataframe()`, `output_dataframe()`
  (`_thaw`) now return independent copies.
- Verified by new Test E sub-checks (direct nested mutation raises;
  caller dict edited after `_deep_freeze` does not propagate).

### Finding 2 — `RunwayBoundary.is_empty()` semantics (FAIL)
`is_empty()` was based only on `last_flight_id`, so a boundary carrying a
stray `runway_release_time` but no flight_id was wrongly treated as empty.

**Fix**: `is_empty()` now returns `True` only when ALL of
`last_flight_id`, `last_operation_type`, `last_recat`, `last_actual_start`,
`runway_release_time` are `None`. A boundary with any field set but no
flight_id is **not** empty and is flagged by `validate_runway_boundary` with
an explicit list of the stray fields.

### Finding 3 — Transition validator completeness (FAIL)
Validator missed COMMITTED → UNSCHEDULED/CANCELLED/missing and did not check
the current partition for duplicate assignment before drawing conclusions.

**Fix** (`validate_state_transition`):
- First traverses the current partition and reports any flight present in
  multiple buckets (cannot mask violations).
- EXECUTED loss reports the prev → new states; a flight that disappears
  entirely from the partition is also reported ("EXECUTED is terminal").
- COMMITTED → PLANNED / FUTURE / UNSCHEDULED / CANCELLED / missing are all
  reported with prev → new states in the message.

### Finding 4 — Input / schedule integrity (FAIL)
Classifier silently ignored unknown ids, duplicate schedule records, and
NaN/±inf scheduled_time (NaN used to fall through to FUTURE).

**Fix** (`validate_inputs`): returns human-readable errors for:
- duplicate id in input df,
- duplicate id in schedule df,
- schedule id not in input df,
- `executed_flight_ids` / `committed_flight_ids` containing id not in input,
- `scheduled_time` that is NaN / ±inf / non-numeric (`pd.to_numeric` with
  `errors="coerce"`),
- missing required columns.
`classify_flights` calls `validate_inputs` up front and raises `ValueError`
with a joined message on any error. NaN is never classified as FUTURE.

### Finding 5 — Aggregate validators (FAIL)
Only individual validators existed; no aggregate checks for
`BoundaryState`/`EpochState`, and builders never validated what they built.

**Fix**: added `validate_boundary_state` and `validate_epoch_state`:
- executed/committed disjoint,
- pending records contain no executed flight,
- pending records have no duplicate ids,
- every pending id (and executed/committed id) in the input universe,
- `runway_boundaries` keys match `RunwayBoundary.runway`,
- every non-empty `RunwayBoundary` passes `validate_runway_boundary`,
- `flights_by_status` is a valid partition and its EXECUTED/COMMITTED
  buckets match the boundary's executed/committed sets,
- `epoch_start <= freeze_end <= lookahead_end == epoch_end`.
`classify_to_boundary` and `build_epoch_state` invoke these validators and
**raise `ValueError`** when the state is inconsistent — they cannot produce an
invalid state.

### Finding 6 — `with_executed()` (FAIL)
Method did not drop the executed flight's record from pending records, leaving
a stale record; semantics were ambiguous about runway metadata.

**Fix**: `with_executed` now (a) adds the id to executed, (b) removes it from
committed, (c) filters it out of `pending_schedule_records`. It explicitly
does NOT update runway boundary metadata (the method does not have DES event
data); this is documented in the docstring and deferred to Phase 2B/C. The
original object is unchanged. Tests verify no stale record and no overlap.

### Finding 7 — Serialization lossless (FAIL)
`json.dumps(..., default=str)` silently stringified anything unknown; NumPy
scalars were not handled; `rng_state` was expected to be a tuple, not the
dict produced by `numpy.random.default_rng(seed).bit_generator.state`.

**Fix** (`_json_safe`): explicit recursive conversion —
- dict/list/tuple/set/frozenset → recursive,
- NumPy `integer/floating/bool_` → Python int/float/bool,
- Enum → `.value`,
- NaN/±inf → raise `ValueError`,
- unsupported type → raise `TypeError` (no `default=str` anywhere).
`rng_state` is stored deep-frozen as a nested dict and round-tripped as a
nested dict; `to_json() → json.loads() → from_dict()` preserves the
structure and integer values of the real NumPy bit-generator state.
Tests inject `np.random.default_rng(12345).bit_generator.state` and assert
structural equivalence after round-trip, plus assert all `scheduled_time`
values come back as Python `int/float` (no numpy dtype leaks).

### Finding 8 — EXECUTED semantics vs MODEL_CONTRACT.md (FAIL)
Comments/diagrams said EXECUTED means "has actual_start"; the contract says
"has actual_end / runway_release_time". Code comments implied the controller
would add an id to `executed_flight_ids` on `actual_start`.

**Fix**: rewrote the state diagram, transition table, and module docstring so
EXECUTED means "runway operation completed/released". Documented that the
Phase 2B/C controller must only add an id once the DES reports release. Did
NOT modify `MODEL_CONTRACT.md`. An optional IN_PROGRESS/STARTED sub-state is
explicitly deferred to Phase 2C and is NOT introduced here.

### Finding 9 — Epoch progression (FAIL)
`validate_epoch_progression` implicitly treated `rolling_step == freeze_horizon`
even though the API exposed both independently.

**Fix**: `validate_epoch_progression(prev, curr, rolling_step=...,
freeze_horizon=...)` now checks `curr.epoch_start >= prev.epoch_start +
rolling_step` (not against `prev.freeze_end`) and additionally flags
`rolling_step < freeze_horizon`. The two parameters are independent by
construction; the simple model `rolling_step == freeze_horizon` is one valid
choice and is documented. Tests verify both the simple case and the
`rolling_step < freeze_horizon` case are flagged correctly.

### Finding 10 — Tests must be able to fail (FAIL)
Original tests returned `True/False` from `test_*`; a broken implementation
could be missed by a non-collecting runner.

**Fix**: every test body uses `assert` (raises `AssertionError`). The runner
wraps each `test_*` in try/except so individual failures are isolated but
the overall result still reflects them. New negative sub-tests added for
every repaired area (see §3).

---

## 2. Files changed

| Path | Type | Change summary |
|------|------|----------------|
| `models/state_models.py` | REWRITTEN | deep immutability helpers (`_FrozenDict`, `_deep_freeze`, `_thaw`, `_json_safe`); `is_empty()` fixed; `with_executed` drops pending records; `validate_inputs`; `validate_boundary_state`; `validate_epoch_state`; completed `validate_state_transition`; `validate_epoch_progression` accepts `rolling_step`/`freeze_horizon`; builders raise on inconsistency; EXECUTED semantics docs. |
| `validation/test_state_models.py` | REWRITTEN | 11 test groups A–K, all `assert`-based; covers nested mutation, post-build input mutation, partial boundary + `is_empty`, COMMITTED→UNSCHEDULED/CANCELLED/missing, duplicate/unknown schedule id, unknown executed id, NaN/inf scheduled_time, executed/committed overlap, stale pending after `with_executed`, NumPy scalar round-trip, real NumPy RNG state round-trip, aggregate inconsistencies. |
| `docs/PHASE2A_STATE_MODEL_DESIGN.md` | UPDATED | EXECUTED diagram/transition wording; new §6 (deep immutability + lossless serialization); expanded §7 (validators incl. the two new aggregate validators); new §8 (epoch progression semantics); deferred IN_PROGRESS/STARTED to Phase 2C. |
| `docs/PHASE2A_IMPLEMENTATION_REPORT.md` | UPDATED | Repair header; test count 11/11; added compileall + dashboard smoke results; headline summary of the repair. |

**Files NOT modified**: `models/des_simulator.py`, `models/milp_solver.py`,
`models/policies.py`, `models/rolling_horizon.py`, `config.py`,
`dashboard/*.py`, `analysis/*.py`, `validation/synthetic_test.py`,
`validation/test_des_consistency.py`, `docs/MODEL_CONTRACT.md`.

---

## 3. New tests added (`validation/test_state_models.py`)

| ID | Test | Asserts (highlights) |
|----|------|----------------------|
| A | State partition | union == input ids; duplicates across buckets detected. |
| B | Boundary classification | executed/committed match partition; pending excludes executed; aggregate validator clean. |
| C | Boundary-edge | `==current_time/==freeze_end/==lookahead_end`, late, executed-in-schedule. |
| D | Executed + transition validator | EXECUTED stays terminal; COMMITTED→{PLANNED,FUTURE,UNSCHEDULED,CANCELLED} each flagged; COMMITTED missing flagged; current-partition duplicate assignment detected before transition conclusion. |
| E | Snapshot immutability (deep) | nested `_FrozenDict.__setitem__` raises; outer pending record `id` reassignment raises; caller dict edited after `_deep_freeze` does not propagate; source DataFrame mutated post-build does not drift ep0 snapshot; frozen dataclass rejects assignment; `pending_dataframe()` / `input_dataframe()` mutations do not leak. |
| F | No-dup / no-missing | classifier raises on duplicate df id; validator flags missing and unknown ids. |
| G | Serialization | NumPy int64/float64/bool round-trip as Python scalars; NaN/±inf rejected; unsupported type rejected; real `np.random.default_rng(12345).bit_generator.state` round-trips structurally; stable JSON; full EpochState round-trip preserves all fields incl. RNG state. |
| H | Runway + progression | release < actual_start flagged; partial boundary (no flight_id) flagged; stray release_time flagged; `is_empty()` semantics; backward epoch start, non-advancing index, `rolling_step < freeze_horizon` flagged. |
| I | Phase 1 import smoke | all Phase 1 modules + state_models import cleanly. |
| J | Input/schedule integrity | duplicate in schedule df; schedule id not in input df; unknown executed id; unknown committed id; NaN scheduled_time; ±inf scheduled_time; non-numeric scheduled_time; missing required column; classifier raises on duplicate df id. |
| K | Aggregate + with_executed | executed/committed overlap flagged; stale pending record flagged; duplicate pending id flagged; boundary key mismatch flagged; non-empty bad boundary propagated; epoch time-invariant violation flagged; partition/boundary mismatch flagged; `with_executed` drops pending record, no overlap, original unchanged; builder raises on unknown executed id. |

All tests run with `assert`; failures surface as `AssertionError` both when
run directly and when collected by a runner.

---

## 4. Commands run (from repository root)

```bash
python validation/test_state_models.py
python validation/synthetic_test.py
python validation/test_des_consistency.py
python -m compileall -q .
```

Dashboard smoke test (run from repo root):

```bash
streamlit run dashboard/app.py --server.headless true --server.port 8765 --browser.gatherUsageStats false
```

(Probe `/_stcore/health` and `/`, then kill the process.)

---

## 5. Test results

| Command | Result |
|---------|--------|
| `python validation/test_state_models.py` | **11/11 PASS** (A–K) |
| `python validation/synthetic_test.py` | **9/9 PASS** (3 instances × 3 policies; no violations) |
| `python validation/test_des_consistency.py` | **6/6 PASS** (Test B wake-dominated + ROT-dominated + both mutation injections) |
| `python -m compileall -q .` | exit **0** (the entire repository compiles cleanly) |
| Dashboard `/_stcore/health` | **HTTP 200**, body `ok` |
| Dashboard `/` | **HTTP 200** (process killed afterward) |

Phase 1 invariants verified post-repair:
- wake-dominated gap == `max(wake, ROT)` (80 s),
- ROT-dominated gap == `ROT_prev` (100 s; `wait_cause == "rot"` reachable),
- wake-only mutation detected (gap collapses),
- release+separation mutation detected (gap inflates),
- `actual_end == runway_release_time` unchanged.

---

## 6. Limitations still present (intentional)

1. `output_schedule_records` and `solver_status` remain `None` placeholder
   fields — no solver is invoked in Phase 2A. Phase 2B populates them.
2. No MILP `boundary` parameter, no FCFS/CPS `initial_state` parameter, no
   rolling controller — all deferred to Phase 2B.
3. No DES per-epoch (`run_epoch`) — deferred to Phase 2C, along with a
   potential IN_PROGRESS/STARTED state between COMMITTED and EXECUTED.
4. `with_executed` does not update `RunwayBoundary` release/ROT metadata;
   the method does not have DES event data. Updating runway boundaries is a
   Phase 2B/C responsibility.
5. `rng_state` round-trip preserves structure and values (lossless) but
   re-feeding it to a NumPy bit-generator and re-running a stream is a
   Phase 2C concern; this phase only stores and restores it.

---

## 7. What was intentionally NOT done

- No Phase 2B work: no boundary-aware MILP solve, no freeze/commit solver
  constraints, no rolling controller loop.
- No DES per epoch / closed-loop.
- No dashboard integration.
- No Monte Carlo closed-loop.
- No change to `MODEL_CONTRACT.md` to justify implementation choices; the
  contract is authoritative and the implementation/comments were aligned
  to it instead.
- No new state enum values (`IN_PROGRESS`/`STARTED`) introduced.

---

## 8. Claim verification (no overclaiming)

The previous report claimed "structural immutability" and "lossless
serialization" without proving them. The repair pass only re-asserts those
claims where tests demonstrate them:

| Claim | Demonstrated by |
|-------|-----------------|
| Deep nested records cannot be mutated | Test E (nested `_FrozenDict` set raises) |
| Caller-side post-build edits do not affect snapshot | Test E (caller dict edited after `_deep_freeze`) |
| Source DataFrame mutation post-build does not affect snapshot | Test E (C1 stays 60.0 after sched mutated) |
| `pending_dataframe()` independent | Test E (mutation does not leak) |
| Round-trip preserves numerics as Python types | Test G (asserts `isinstance(rec["scheduled_time"], (int, float))`) |
| Real NumPy RNG state round-trips | Test G (`np.random.default_rng(12345).bit_generator.state`) |
| No `default=str` fallback | `_json_safe` raises on unsupported types (Test G) |
| NaN/inf rejected | Test G + `classify_flights` raises |
| Builders cannot produce invalid state | Test K (builder raises on unknown executed id) |

---

## 9. Reviewer checkpoints

1. Phase 1 logic is untouched — re-ran Phase 1 regression; synthetic 9/9,
   des_consistency 6/6 PASS with Test B both branches and both mutation
   injections still detected.
2. `actual_end ≡ runway_release_time` is unchanged in
   `des_simulator.py` and `MODEL_CONTRACT.md`; the new `runway_release_time`
   field on `RunwayBoundary` only adds a descriptive diagnostic, it does not
   redefine the separation reference.
3. No hard-coded horizons: `grep -n "900\|3600\|15\|30\|60"` in
   `models/state_models.py` returns only function comments and literal
   defaults that are always overridden by parameters at the call site.
4. All validators return `list[str]` messages, never bare booleans.
5. Tests use `assert`; runner isolates failures via try/except.

---

## PHASE 2A REPAIR COMPLETE

1. **Files changed:** `models/state_models.py` (rewritten),
   `validation/test_state_models.py` (rewritten with assertions),
   `docs/PHASE2A_STATE_MODEL_DESIGN.md` (updated),
   `docs/PHASE2A_IMPLEMENTATION_REPORT.md` (updated),
   `docs/PHASE2A_REPAIR_REPORT.md` (new).
2. **Tests:** state_models 11/11 PASS; Phase 1 regression synthetic 9/9 and
   des_consistency 6/6 PASS; `python -m compileall -q .` exit 0; dashboard
   smoke `ok`/200 verified.
3. **State transitions supported:** UNSCHEDULED→FUTURE→PLANNED→COMMITTED→EXECUTED
   (EXECUTED = runway released, per MODEL_CONTRACT.md §3; IN_PROGRESS/STARTED
   deferred to Phase 2C). All invalid transitions (EXECUTED loss;
   COMMITTED→PLANNED/FUTURE/UNSCHEDULED/CANCELLED/missing) detected with
   prev→new messages.
4. **Not implemented:** Phase 2B boundary-aware MILP, rolling controller,
   DES per epoch, closed-loop, dashboard, MC closed-loop — all deferred.
5. **Reviewer checkpoints:** Phase 1 regression PASS confirmed, deep
   immutability and lossless serialization now backed by failing-capable
   tests, no overclaiming.