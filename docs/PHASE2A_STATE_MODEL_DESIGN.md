# PHASE 2A — STATE MODEL DESIGN

> Scope: Data structures and pure functions needed for rolling-horizon
> scheduling. Phase 2A deliberately stops short of running the solver, DES,
> or the closed-loop controller.
> Reference: docs/MODEL_CONTRACT.md §3 (flight states), §4 (rolling horizon).
> Implementation: `models/state_models.py`, `validation/test_state_models.py`.
>
> **Revision (repair pass)**: deep immutability, is_empty fix, transition
> validator completeness, input/schedule integrity, aggregate validators,
> with_executed record dropping, lossless serialization (NumPy scalars +
> real RNG state, no `default=str`), EXECUTED semantics aligned with
> MODEL_CONTRACT §3, and explicit `rolling_step`/`freeze_horizon`.
> See `docs/PHASE2A_REPAIR_REPORT.md` for the change list.

## 1. Flight state diagram

```
                  ┌──────────────┐
                  │  UNSCHEDULED │  known to system, has input data
                  │              │  (id, recat, op, runway, E, T, L)
                  └──────┬───────┘
                         │ schedule produced by an optimizer window
                         ▼
                  ┌──────────────┐
                  │    FUTURE    │  scheduled_time >= lookahead_end
                  │              │  (outside current lookahead window)
                  └──────┬───────┘
                         │ time advances; scheduled_time < lookahead_end
                         ▼
                  ┌──────────────┐
                  │   PLANNED    │  freeze_end <= scheduled_time
                  │              │  < lookahead_end
                  └──────┬───────┘  (may be re-optimized in next epoch)
                         │ time advances; scheduled_time < freeze_end
                         ▼
                  ┌──────────────┐
                  │  COMMITTED   │  scheduled_time < freeze_end
                  │              │  (locked within this epoch)
                  └──────┬───────┘
                         │ DES reports runway operation COMPLETE/released
                         │   (has actual_end / runway_release_time)
                         ▼
                  ┌──────────────┐
                  │   EXECUTED   │  runway released (terminal)
                  └──────────────┘
```

`CANCELLED` exists in the enum for future use but is **not produced by any
Phase 2A logic**; the validator flags a non-empty CANCELLED partition as an
error.

### EXECUTED semantics (aligned with MODEL_CONTRACT.md §3)

The contract's authoritative definition: a flight is **executed** once it
has completed its runway operation in simulation (it has `actual_end` /
`runway_release_time`). Phase 2A does not run the DES, so the state model
identifies EXECUTED flights by their `id` being supplied in
`executed_flight_ids`. The Phase 2B/C controller is required to only add
a flight to `executed_flight_ids` once the DES reports the runway release,
NOT merely on `actual_start`. A finer-grained IN_PROGRESS / STARTED state
would let us mark "begun but not yet released"; that refinement is **deferred
to Phase 2C** and is intentionally NOT introduced here (MODEL_CONTRACT.md
is left unchanged).

---

## 2. State transition conditions

| From → To     | Condition                                                                 |
|---------------|---------------------------------------------------------------------------|
| UNSCHEDULED → FUTURE    | an optimizer assigns a `scheduled_time` to the flight.        |
| FUTURE → PLANNED       | wallclock advances so `scheduled_time < lookahead_end`.       |
| PLANNED → COMMITTED    | wallclock advances so `scheduled_time < freeze_end`.          |
| COMMITTED → EXECUTED   | the DES reports the runway operation has **completed/released** (the controller adds the id to `executed_flight_ids` only after `actual_end`/`runway_release_time` is produced). |
| any → CANCELLED        | not exercised in Phase 2A.                                                  |

**Irreversibility rules (enforced by `validate_state_transition`):**
- `EXECUTED` in epoch *k* must remain `EXECUTED` in epoch *k+1*. Any loss
  is reported with the offending prev → new states the flight moved to;
  a flight that disappears from the partition (in no bucket) is also
  reported as a violation (`EXECUTED is terminal`).
- `COMMITTED` in epoch *k* may only move to `EXECUTED` (or stay
  `COMMITTED`) in epoch *k+1`. Moving to `PLANNED`, `FUTURE`,
  `UNSCHEDULED`, or `CANCELLED` in the same step is reported as a
  commitment violation, including the prev → new states.
- Before any conclusion is drawn, the **current** partition is first
  checked for duplicate assignment (a flight present in multiple buckets);
  ambiguous placements are reported and cannot mask violations.

### 3.2 `BoundaryState` (aggregate, immutable)

`BoundaryState` deep-freezes every record at the constructor. Callers can
pass raw mutable dicts/lists directly; the constructor freezes them. The
runway map is normalized: a `RunwayBoundary` is kept as-is; a `Mapping`
(raw dict) is converted to a NEW `RunwayBoundary(**dict(value))` with no
alias to the caller's dict; any other type raises `TypeError`. The map is
then wrapped in `MappingProxyType` (read-only). Mutating the source
DataFrame cannot corrupt the snapshot.
- `with_executed(ids)` returns a **new** `BoundaryState` with the ids added
  to the executed set, removed from committed, AND removed from
  `pending_schedule_records` (so no stale record remains); it does not
  touch the original. It does NOT update runway boundary metadata (recording
  release/ROT requires DES event data not available to the method — that is
  Phase 2B/C).
- `pending_dataframe()` reconstructs a fresh, independent DataFrame.

### 3.3 Initialization

A starting epoch can be built from a full schedule via:

```python
boundary, partition = classify_to_boundary(
    df, schedule_df, current_time, freeze_horizon, lookahead_horizon,
    executed_flight_ids={...}, runway_boundaries={...}, epoch_index=0, seed=seed)
```

or, for an EpochState envelope:

```python
epoch = build_epoch_state(
    df, schedule_df, epoch_index, epoch_start,
    freeze_horizon, lookahead_horizon, rolling_step,
    executed_flight_ids={...}, runway_boundaries={...}, seed=seed)
```

Both builders validate input integrity and the resulting state, and raise
`ValueError` on any inconsistency — they cannot produce an invalid state.

---

## 4. `EpochState` (immutable)

```python
@dataclass(frozen=True)
class EpochState:
    epoch_index:        int
    epoch_start:        float
    epoch_end:          float       # = epoch_start + lookahead_horizon
    freeze_end:         float       # = epoch_start + freeze_horizon
    lookahead_end:      float       # = epoch_end
    boundary_state:     BoundaryState
    flights_by_status:  Mapping[FlightStatus, tuple[str,...]]
    input_schedule_records:    tuple[dict, ...]
    output_schedule_records:   Optional[tuple[dict, ...]] = None
    solver_status:              Optional[str]             = None
    metadata:                   Mapping[str, Any]
```

- `output_schedule_records` and `solver_status` are `None` in Phase 2A and
  will be populated by Phase 2B when the solver actually runs.
- `metadata` stores the horizon widths, rolling step, and partition counts
  for log inspection, frozen recursively (`MappingProxyType` wrapping a
  `_FrozenDict` so inner dicts cannot be mutated either).

---

## 5. Boundary rules at freeze / lookahead

All intervals are **half-open** (lower bound inclusive, upper bound
exclusive):

```
freeze_end      = current_time + freeze_horizon
lookahead_end   = current_time + lookahead_horizon

COMMITTED :  scheduled_time <  freeze_end
PLANNED   :  freeze_end      <= scheduled_time < lookahead_end
FUTURE    :  scheduled_time  >= lookahead_end
EXECUTED  :  flight_id is in executed_flight_ids  (overrides all else)
UNSCHEDULED: no scheduled_time entry in the schedule DataFrame
```

Edge cases handled explicitly:

| scheduled_time              | Result (when not executed) |
|-----------------------------|----------------------------|
| `== current_time`           | COMMITTED (`freeze_end > current_time` when `freeze_horizon > 0`) |
| `== freeze_end`             | PLANNED (outside freeze)   |
| `== lookahead_end`          | FUTURE  (outside lookahead) |
| `< current_time` (late, not executed) | COMMITTED (still inside freeze) |
| executed flight still present in schedule DataFrame | EXECUTED (recognized by id) |
| NaN / ±inf / non-numeric `scheduled_time` | rejected up front by `validate_inputs` (never classified as FUTURE) |

`lookahead_horizon >= freeze_horizon` is enforced by `classify_flights`.
No hard-coded 15 / 30 / 60 minute values exist anywhere.

---

## 6. Snapshot and serialize (deep immutability)

### 6.1 Deep immutability

Outer frozen dataclasses are not sufficient: the inner dicts/lists can still
be mutated. The implementation adds **recursive freeze AT THE PUBLIC
CONSTRUCTORS** so callers never need to pre-freeze:

- `RunwayBoundary`, `BoundaryState`, `EpochState` are `@dataclass(frozen=True)`
  (outer layer rejects attribute assignment).
- Inner dicts use a `_FrozenDict` (`dict` subclass overriding all mutators
  to raise `TypeError`). `_deep_freeze(v)` recursively turns:
  - dict → `_FrozenDict` of frozen keys/values,
  - list / tuple → tuple of frozen items,
  - set / frozenset → frozenset of frozen items,
  - NumPy scalar → Python scalar (so even scalar types cannot be mutated).
- **`BoundaryState.__post_init__`** deep-freezes every record in
  `pending_schedule_records` (and `rng_state`). **`EpochState.__post_init__`**
  deep-freezes every record in `input_schedule_records`,
  `output_schedule_records`, and `metadata`. Callers can pass raw mutable
  dicts/lists directly; the constructor freezes them. `_deep_freeze` is
  idempotent on already-frozen data.
- `from_dict()` goes through the constructor, so deserialized objects are
  also immutable.
- `dataclasses.replace()` goes through `__post_init__`, so the result of
  `replace(...)` preserves deep immutability.
- `pending_dataframe()`, `input_dataframe()`, `output_dataframe()` use
  `_thaw(record)` (which handles any `Mapping` recursively) and always
  return independent mutable copies, including nested dict/list in cells.

### 6.2 Lossless serialization

`to_dict()` / `to_json()` use a controlled, recursive `_json_safe`:
- dict / list / tuple / set / frozenset → recursive,
- NumPy `integer/floating/bool_` → Python int/float/bool,
- `Enum` → its `.value`,
- `NaN` / `±inf` floats → raise `ValueError` (no silent stringification),
- any unsupported type → raise `TypeError` (the implementation does NOT use
  `json.dumps(..., default=str)`).

**`RunwayBoundary.to_dict()`** also routes every field through `_json_safe`,
so NumPy scalars in `last_actual_start` / `runway_release_time` become
Python `int`/`float`, NaN/±inf raise `ValueError`, and unsupported types
raise `TypeError`. No runway metadata field bypasses the JSON-safe path.

`rng_state` supports the real NumPy bit-generator state
(`numpy.random.default_rng(seed).bit_generator.state`), a nested dict of
dicts/lists/ints — stored deep-frozen and round-tripped as a nested dict.
`to_json() → json.loads() → from_dict()` preserves the structure and
integer values so the state can be compared structurally or re-fed to a bit
generator in Phase 2C.

`from_dict(json.loads(to_json()))` reconstructs an equivalent object
preserving `current_time`, `epoch_index`, executed/committed sets, runway
boundary metadata, pending/input/output records (with Python numeric
types), `flights_by_status`, `solver_status`, `metadata`, `seed`, and
`rng_state`. Two consecutive `to_json()` calls are byte-identical.

---

## 7. Validators

| Validator                       | Flags |
|---------------------------------|-------|
| `validate_inputs`               | duplicate id in input df; duplicate id in schedule df; schedule id not in input df; executed/committed set id not in input df; `scheduled_time` NaN / ±inf / non-numeric; missing required columns. |
| `validate_classification`       | a flight id in multiple states; duplicate within one state; missing ids (in df but not in partition); extra ids (in partition but not in df); anything in CANCELLED. |
| `validate_runway_boundary`      | `runway_release_time < last_actual_start`; partial boundary (fields set but `last_flight_id` is None) with explicit stray field names; populated boundary missing `last_recat` / `last_operation_type`; unknown `last_operation_type`. |
| `validate_boundary_state`       | executed / committed overlap; pending record for an executed flight still present; duplicate id in pending records; pending id not in input universe; executed/committed id not in input universe; runway_boundaries key ≠ `RunwayBoundary.runway`; every non-empty boundary delegated to `validate_runway_boundary`. |
| `validate_epoch_state`          | epoch time invariant `epoch_start <= freeze_end <= lookahead_end == epoch_end`; delegates to `validate_boundary_state`; `flights_by_status` flight in multiple states; duplicate id within one state; CANCELLED non-empty (Phase 2A); when `input_ids` provided: input id missing from partition, partition id not in input universe (exact cover); `flights_by_status` EXECUTED/COMMITTED mismatch with boundary executed/committed; duplicate id in input records. |
| `validate_epoch_progression`    | epoch index did not advance; epoch start / end went backward; epoch start precedes `prev.epoch_start + rolling_step`; `rolling_step < freeze_horizon` (would start before previous freeze slice ends). |
| `validate_state_transition`     | duplicate assignment in the current partition (checked first, cannot mask violations); EXECUTED lost between epochs (with prev → new states; a flight that disappears entirely is also reported); COMMITTED moving to PLANNED / FUTURE / UNSCHEDULED / CANCELLED or disappearing in the same step (with prev → new states). |

Every validator returns a **list of human-readable error strings** (empty
list = valid), never a bare boolean. Builders (`classify_to_boundary`,
`build_epoch_state`) call `validate_inputs` + the corresponding aggregate
validator and raise `ValueError` on any inconsistency — they cannot produce
an invalid state.

---

## 8. Epoch progression semantics (NON-OVERLAP policy)

**Policy:** `rolling_step >= freeze_horizon` is REQUIRED.

This guarantees the next epoch never starts before the previous freeze slice
ends, so no flight can be simultaneously COMMITTED in epoch *k* and
re-considered as PLANNED in epoch *k+1*. A `rolling_step` smaller than
`freeze_horizon` would create overlapping freeze slices and require a
carry-over controller (to reconcile the overlap) which is **not**
implemented in this phase. `build_epoch_state` therefore **rejects**
`rolling_step < freeze_horizon` with a `ValueError`, and
`validate_epoch_progression(prev, curr, rolling_step=..., freeze_horizon=...)`
flags it as well. The validator also checks
`curr.epoch_start >= prev.epoch_start + rolling_step` (monotonic advance).

The simple and recommended setup is `rolling_step == freeze_horizon`
(equivalent to the current `HORIZON_SLIDE` model in `config.py`). A larger
`rolling_step` (skipping ahead) is also valid. Smaller values are not
supported until a carry-over controller is added in a future phase.

---

## 9. Out of scope (deferred)

The following are intentionally **not** implemented in Phase 2A and belong
to Phase 2B / 2C / 3:

- Calling `milp_solver.solve_milp` (or any policy) inside an epoch.
- Passing `BoundaryState` as initial constraints to the MILP (the
  `boundary` parameter on `solve_milp` will be added in Phase 2B).
- Running `des_simulator` per-epoch (`run_epoch()`).
- The rolling-horizon controller loop itself (`models/closed_loop.py` /
  a new `models/rolling_horizon_v2.py`).
- Freeze / commit constraints *inside the solver*.
- Dashboard integration of rolling horizon.
- Monte Carlo closed-loop.
- An IN_PROGRESS / STARTED sub-state between COMMITTED and EXECUTED (deferred
  to Phase 2C, when closed-loop DES per epoch exists).
- Any change to `models/des_simulator.py` separation logic (Phase 1 logic is
  preserved untouched).

`models/rolling_horizon.py` (the existing v2 orchestrator) is **not
modified**; Phase 2A is additive only.