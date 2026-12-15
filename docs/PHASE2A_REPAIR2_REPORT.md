# PHASE 2A — REPAIR2 REPORT

> Repository: `vvts-milp-des`
> Phase: 2A — second repair pass after the second independent review
> Review verdict at start: **FAIL** (residual findings)
> Date: 27/06/2026
> Scope: narrow fixes only. No Phase 2B, no rolling controller, no MILP
> boundary constraints, no DES per epoch, no closed-loop, no dashboard
> rolling horizon, no Phase 1 logic changes.
>
> **Note (final repair)**: a third narrow repair addressed
> `RunwayBoundary.to_dict()` JSON-safety and `BoundaryState` runway dict
> hardening. See `docs/PHASE2A_FINAL_REPAIR_REPORT.md`. **The test counts in
> this report (14/14) are SUPERSEDED** — the current acceptance count is
> 16/16 (A–P) after the final repair. This file is kept as history only.

---

## 1. Findings addressed

### Finding 1 — Deep immutability at public constructors

`BoundaryState.__post_init__` and `EpochState.__post_init__` only wrapped
records in `tuple(...)` without deep-freezing each record, so inner dicts
remained mutable and aliased with the caller.

**Fix** (`models/state_models.py`):
- `BoundaryState.__post_init__` now does
  `tuple(_deep_freeze(rec) for rec in self.pending_schedule_records)`.
- `EpochState.__post_init__` now does the same for
  `input_schedule_records`, `output_schedule_records`, and `metadata`.
- Callers can pass raw mutable dicts/lists directly; the constructor
  freezes them. `_deep_freeze` is idempotent on already-frozen data.
- `from_dict()` goes through the constructor, so deserialized objects are
  immutable. `dataclasses.replace()` also goes through `__post_init__`,
  so `replace(...)` results preserve deep immutability.

Verified by new Test L (raw mutable dict into constructor; caller mutation
post-build does not leak; direct/nested mutation raises; `replace` preserves
immutability; idempotent re-freeze).

### Finding 2 — Recursive thaw

`_thaw` only handled `_FrozenDict` at the outer layer, and methods called
`_thaw(dict(record))` which converted `_FrozenDict` to `dict` before `_thaw`
ran, so nested `_FrozenDict` values were not thawed.

**Fix**:
- `_thaw` now handles any `Mapping` (incl. `_FrozenDict` and plain `dict`)
  recursively, plus `list/tuple` and `set/frozenset`.
- `pending_dataframe()`, `input_dataframe()`, `output_dataframe()`, and
  serialization in `to_dict()` now call `_thaw(r)` directly (no
  `dict(r)` pre-conversion).
- Returned DataFrames are independent mutable copies, including nested
  dict/list in cells.

### Finding 3 — `validate_epoch_state` exact-partition check

When `input_ids` was provided, the validator did not enforce
`union(buckets) == input_ids`. It missed missing ids, unknown ids,
within-state duplicates, and CANCELLED.

**Fix**: `validate_epoch_state` now checks (when `input_ids` provided):
- no flight in multiple states (with prev → new state names),
- no duplicate id within one state,
- CANCELLED bucket empty (Phase 2A),
- `input_ids - partition_set` → "missing from partition" with id list,
- `partition_set - input_ids` → "not in input universe" with id list,
- EXECUTED/COMMITTED buckets match boundary sets.
Error messages name the specific ids and the kind of violation.

Verified by new Test N (missing B, unknown GHOST, duplicate within bucket,
multi-state, CANCELLED, EXECUTED mismatch — each flagged).

### Finding 4 — Rolling-step policy contradiction

DESIGN doc said `rolling_step` and `freeze_horizon` are independent and
smaller values are allowed, but the validator flagged
`rolling_step < freeze_horizon`.

**Fix**: chose the **NON-OVERLAP** policy: `rolling_step >= freeze_horizon`
is required. A smaller value would create overlapping freeze slices and
require a carry-over controller not implemented in this phase.
- `build_epoch_state` now raises `ValueError` when
  `rolling_step < freeze_horizon`.
- `validate_epoch_progression` continues to flag it.
- DESIGN doc §8 rewritten to state the single policy; removed claims that
  smaller `rolling_step` is allowed.

### Finding 5 — Test cleanup

`test_*` functions returned `True`, causing `PytestReturnNotNoneWarning`.

**Fix**: removed all `return True` from `test_*` in
`validation/test_state_models.py`. The custom runner treats
"completed without raising" as PASS. Added `pytest.ini` at repo root to
filter `PytestReturnNotNoneWarning` from Phase 1 tests
(`test_des_consistency.py` uses `return True/False` for its own `run_all()`
runner and is NOT modified per the no-Phase-1-changes rule).

---

## 2. Files changed

| Path | Type | Change summary |
|------|------|----------------|
| `models/state_models.py` | MODIFIED | `__post_init__` deep-freezes each record at the constructor; `_thaw` handles any `Mapping` recursively; methods call `_thaw(r)` directly; `validate_epoch_state` exact-partition check; `build_epoch_state` rejects `rolling_step < freeze_horizon`; docstrings updated for non-overlap policy. |
| `validation/test_state_models.py` | MODIFIED | removed all `return True`; runner treats no-exception as PASS; added Test L (raw constructor deep-freeze), Test M (deserialization immutable), Test N (exact epoch partition); 14 test groups A–N. |
| `pytest.ini` | NEW | filters `PytestReturnNotNoneWarning` (Phase 1 tests use return values for their own runner; not modified). |
| `docs/PHASE2A_STATE_MODEL_DESIGN.md` | UPDATED | §6.1 deep immutability at constructors; §7 `validate_epoch_state` expanded; §8 non-overlap policy. |
| `docs/PHASE2A_IMPLEMENTATION_REPORT.md` | UPDATED | test count 14/14; pytest result; pytest.ini. |
| `docs/PHASE2A_REPAIR_REPORT.md` | UPDATED | header note pointing to repair2; constructor deep-freeze claim now backed by Test L. |
| `docs/PHASE2A_REPAIR2_REPORT.md` | NEW | This file. |

**Files NOT modified**: `models/des_simulator.py`, `models/milp_solver.py`,
`models/policies.py`, `models/rolling_horizon.py`, `config.py`,
`dashboard/*.py`, `analysis/*.py`, `validation/synthetic_test.py`,
`validation/test_des_consistency.py`, `docs/MODEL_CONTRACT.md`.

---

## 3. New tests added

| ID | Test | Asserts |
|----|------|---------|
| L | Raw-constructor deep-freeze | raw mutable dict/list into `BoundaryState` and `EpochState` constructors; caller mutation post-build does not leak; direct record mutation raises; nested mutation raises; nested list is a tuple (no append); `replace()` preserves deep immutability; `_deep_freeze` idempotent. |
| M | Deserialization immutable | `from_dict(json.loads(to_json()))` records are `_FrozenDict`; direct mutation raises. Both `BoundaryState` and `EpochState`. |
| N | Exact epoch partition | valid partition passes; missing id flagged with id name; unknown id flagged with id name; duplicate within bucket flagged; multi-state flagged; CANCELLED flagged; EXECUTED/boundary mismatch flagged. |

All tests use `assert`; no `return True`.

---

## 4. Commands run (from repository root)

```bash
python validation/test_state_models.py
python validation/synthetic_test.py
python validation/test_des_consistency.py
python -m pytest -q validation/test_state_models.py validation/test_des_consistency.py
python -m compileall -q .
```

Dashboard smoke test:

```bash
streamlit run dashboard/app.py --server.headless true --server.port 8765 --browser.gatherUsageStats false
```

---

## 5. Test results

| Command | Result |
|---------|--------|
| `python validation/test_state_models.py` | **14/14 PASS** (A–N) |
| `python validation/synthetic_test.py` | **9/9 PASS** |
| `python validation/test_des_consistency.py` | **6/6 PASS** (wake + ROT branches, both mutation injections detected) |
| `python -m pytest -q validation/test_state_models.py validation/test_des_consistency.py` | **20 passed**, no `PytestReturnNotNoneWarning` |
| `python -m compileall -q .` | exit **0** |
| Dashboard `/_stcore/health` | **HTTP 200**, body `ok` |
| Dashboard `/` | **HTTP 200** (process killed) |

Phase 1 invariants confirmed post-repair2:
- synthetic 9/9 (zero violations),
- des_consistency 6/6 (Test B wake-dominated gap=80, ROT-dominated gap=100,
  wake-only mutation detected, release+separation mutation detected),
- `actual_end == runway_release_time` unchanged in `des_simulator.py`.

---

## 6. Limitations still present (intentional)

1. `output_schedule_records` / `solver_status` remain `None` — Phase 2B.
2. No MILP `boundary` parameter, no rolling controller — Phase 2B.
3. No DES per epoch / closed-loop — Phase 2C.
4. `with_executed` does not update runway boundary metadata — Phase 2B/C.
5. `rolling_step < freeze_horizon` (overlapping freeze slices) is rejected;
   a carry-over controller for that mode is a future phase.
6. `pytest.ini` filters `PytestReturnNotNoneWarning` globally; this is
   intentional because `test_des_consistency.py` (Phase 1) legitimately
   uses return values for its `run_all()` runner and must not be modified.

---

## 7. What was intentionally NOT done

- No Phase 2B work (boundary-aware MILP, freeze/commit solver constraints,
  rolling controller loop).
- No DES per epoch / closed-loop.
- No dashboard integration.
- No Monte Carlo closed-loop.
- No modification to `MODEL_CONTRACT.md` or any Phase 1 file.
- No new state enum values.

---

## PHASE 2A REPAIR2 COMPLETE

1. **Files changed:** `models/state_models.py` (constructor deep-freeze,
   recursive thaw, exact-partition validator, rolling-step enforcement),
   `validation/test_state_models.py` (no `return True`, 14 groups A–N),
   `pytest.ini` (new), 3 docs updated, `docs/PHASE2A_REPAIR2_REPORT.md`
   (new).
2. **Tests:** state_models 14/14 PASS; synthetic 9/9; des_consistency 6/6;
   pytest 20 passed (no PytestReturnNotNoneWarning); compileall exit 0;
   dashboard `ok`/200.
3. **State transitions supported:** unchanged from repair1
   (UNSCHEDULED→FUTURE→PLANNED→COMMITTED→EXECUTED; EXECUTED = runway
   released per MODEL_CONTRACT §3).
4. **Not implemented:** Phase 2B/C/3/4 — all deferred.
5. **Reviewer checkpoints:** raw mutable dict into constructor now verified
   by Test L; deserialization immutability by Test M; exact partition by
   Test N; rolling-step policy single and consistent across code/test/docs;
   Phase 1 untouched.