# PHASE 2A — FINAL REPAIR REPORT

> Repository: `vvts-milp-des`
> Phase: 2A — final narrow repair after the third independent review
> Review verdict at start: **PASS WITH CONDITIONS**
> Date: 27/06/2026
> Scope: 3 narrow fixes only. No Phase 2B, no rolling controller, no MILP
> boundary constraints, no DES per epoch, no closed-loop, no dashboard
> rolling horizon, no Phase 1 logic or test changes.

---

## 1. Findings addressed

### Finding 1 — `RunwayBoundary.to_dict()` bypassed `_json_safe`

`RunwayBoundary.to_dict()` returned raw field values without routing them
through `_json_safe`. NumPy scalars in `last_actual_start` /
`runway_release_time` caused `to_json()` to raise
`TypeError: Object of type int64 is not JSON serializable`. NaN/±inf in
runway times were also not rejected.

**Fix** (`models/state_models.py`, `RunwayBoundary.to_dict()`):
```python
def to_dict(self) -> dict:
    return {k: (_json_safe(v) if v is not None else None)
            for k, v in asdict(self).items()}
```
Every field now goes through `_json_safe`: NumPy int→Python int, NumPy
float→Python float, NumPy bool→Python bool, NaN/±inf→`ValueError`,
unsupported→`TypeError`. No `default=str`.

Verified by new Test O: constructs a `RunwayBoundary` with `np.int64(100)`
and `np.float64(150.5)`, round-trips through `to_dict`/`to_json`/`from_dict`,
asserts Python `int`/`float` types and value equality; NaN and +inf in
runway times each raise `ValueError`.

### Finding 2 — `BoundaryState` constructor kept alias to raw runway dict

A caller could pass a raw mutable dict as a `runway_boundaries` value; the
constructor kept a reference to it, so later caller mutation leaked into
the snapshot.

**Fix** (`models/state_models.py`, `BoundaryState.__post_init__`):
normalizes every value before wrapping the map in `MappingProxyType`:
- `RunwayBoundary` → kept as-is,
- `Mapping` (raw dict) → `RunwayBoundary(**dict(value))` (new instance, no
  alias to the caller's dict),
- any other type → `TypeError`.

Verified by new Test P: raw dict in constructor; caller mutation post-build
does not leak; outer map is read-only (`MappingProxyType` rejects
`__setitem__` and `__delitem__`); int and list values each raise
`TypeError`.

### Finding 3 — Documentation sync

- `PHASE2A_IMPLEMENTATION_REPORT.md`: test count updated to 16/16 (A–P);
  pytest result updated to 22 passed.
- `PHASE2A_REPAIR_REPORT.md` (repair1): header marked **SUPERSEDED** — the
  11/11 count is no longer the current acceptance; file kept as history.
- `PHASE2A_REPAIR2_REPORT.md` (repair2): header marked **SUPERSEDED** — the
  14/14 count is no longer the current acceptance; file kept as history.
- `PHASE2A_STATE_MODEL_DESIGN.md`: §3.2 documents runway dict normalization;
  §6.2 documents `RunwayBoundary.to_dict()` routing through `_json_safe`;
  the rolling-step policy remains NON-OVERLAP (`rolling_step >=
  freeze_horizon`) with no claim that smaller values are allowed.

`pytest.ini` was NOT expanded — it still only filters
`PytestReturnNotNoneWarning` (for Phase 1 tests that use return values in
their own runner). Phase 2A tests use `assert` and do not return values.

---

## 2. Files changed

| Path | Type | Change summary |
|------|------|----------------|
| `models/state_models.py` | MODIFIED | `RunwayBoundary.to_dict()` routes every field through `_json_safe`; `BoundaryState.__post_init__` normalizes raw dict runway_boundaries into `RunwayBoundary` (no alias), rejects non-Mapping/non-RunwayBoundary with `TypeError`. |
| `validation/test_state_models.py` | MODIFIED | added Test O (NumPy runway serialization + NaN/inf rejection + round-trip) and Test P (raw runway dict constructor + caller mutation isolation + outer map read-only + TypeError on bad types); runner updated to 16 groups A–P. |
| `docs/PHASE2A_STATE_MODEL_DESIGN.md` | UPDATED | §3.2 runway normalization; §6.2 RunwayBoundary JSON-safety. |
| `docs/PHASE2A_IMPLEMENTATION_REPORT.md` | UPDATED | test count 16/16; pytest 22 passed. |
| `docs/PHASE2A_REPAIR_REPORT.md` | UPDATED | header marked SUPERSEDED (11/11 → history). |
| `docs/PHASE2A_REPAIR2_REPORT.md` | UPDATED | header marked SUPERSEDED (14/14 → history). |
| `docs/PHASE2A_FINAL_REPAIR_REPORT.md` | NEW | This file. |

**Files NOT modified**: `models/des_simulator.py`, `models/milp_solver.py`,
`models/policies.py`, `models/rolling_horizon.py`, `config.py`,
`dashboard/*.py`, `analysis/*.py`, `validation/synthetic_test.py`,
`validation/test_des_consistency.py`, `docs/MODEL_CONTRACT.md`,
`pytest.ini`.

---

## 3. New tests added

| ID | Test | Asserts |
|----|------|---------|
| O | Runway serialization (NumPy + NaN/inf) | `RunwayBoundary` with `np.int64`/`np.float64` in `last_actual_start`/`runway_release_time`; `to_dict` yields Python int/float; `to_json` succeeds; `json.loads` + `from_dict` preserves values and numeric types; NaN and +inf in runway times each raise `ValueError`. |
| P | Raw runway dict constructor | raw dict normalized to `RunwayBoundary` (no alias); caller mutation post-build does not leak; outer map rejects `__setitem__`/`__delitem__` (MappingProxyType); int and list runway values each raise `TypeError`. |

Both tests use `assert`; no `return True`.

---

## 4. Commands run (from repository root)

```bash
python validation/test_state_models.py
python validation/synthetic_test.py
python validation/test_des_consistency.py
python -m pytest -q validation/test_state_models.py validation/test_des_consistency.py
python -m compileall -q .
```

Dashboard smoke:

```bash
streamlit run dashboard/app.py --server.headless true --server.port 8765 --browser.gatherUsageStats false
```

---

## 5. Test results

| Command | Result |
|---------|--------|
| `python validation/test_state_models.py` | **16/16 PASS** (A–P) |
| `python validation/synthetic_test.py` | **9/9 PASS** |
| `python validation/test_des_consistency.py` | **6/6 PASS** (wake + ROT branches, both mutation injections detected) |
| `python -m pytest -q validation/test_state_models.py validation/test_des_consistency.py` | **22 passed**, no `PytestReturnNotNoneWarning` |
| `python -m compileall -q .` | exit **0** |
| Dashboard `/_stcore/health` | **HTTP 200**, body `ok` |
| Dashboard `/` | **HTTP 200** (process killed) |

Phase 1 invariants confirmed post-final-repair:
- synthetic 9/9 (zero violations),
- des_consistency 6/6 (Test B wake-dominated gap=80, ROT-dominated gap=100,
  wake-only mutation detected, release+separation mutation detected),
- `actual_end == runway_release_time` unchanged in `des_simulator.py`.

---

## 6. Limitations still present (intentional, deferred)

1. `output_schedule_records` / `solver_status` remain `None` — Phase 2B.
2. No MILP `boundary` parameter, no rolling controller — Phase 2B.
3. No DES per epoch / closed-loop — Phase 2C.
4. `with_executed` does not update runway boundary metadata — Phase 2B/C.
5. `rolling_step < freeze_horizon` (overlapping freeze slices) is rejected;
   a carry-over controller for that mode is a future phase.
6. `pytest.ini` filters `PytestReturnNotNoneWarning` globally for Phase 1
   tests; this filter was NOT expanded to cover Phase 2A tests (they use
   `assert` and return `None`).

---

## 7. What was intentionally NOT done

- No Phase 2B work (boundary-aware MILP, freeze/commit solver constraints,
  rolling controller loop).
- No DES per epoch / closed-loop.
- No dashboard integration.
- No Monte Carlo closed-loop.
- No modification to `MODEL_CONTRACT.md` or any Phase 1 file/test.
- No new state enum values.
- No expansion of `pytest.ini` warning filters.

---

## PHASE 2A FINAL REPAIR COMPLETE

1. **Files changed:** `models/state_models.py` (RunwayBoundary JSON-safety +
   runway dict hardening), `validation/test_state_models.py` (+Test O, +Test
   P, 16 groups A–P), 4 docs updated, `docs/PHASE2A_FINAL_REPAIR_REPORT.md`
   (new).
2. **Tests:** state_models 16/16 PASS; synthetic 9/9; des_consistency 6/6;
   pytest 22 passed (no PytestReturnNotNoneWarning); compileall exit 0;
   dashboard `ok`/200.
3. **State transitions supported:** unchanged
   (UNSCHEDULED→FUTURE→PLANNED→COMMITTED→EXECUTED; EXECUTED = runway
   released per MODEL_CONTRACT §3).
4. **Not implemented:** Phase 2B/C/3/4 — all deferred.
5. **Reviewer checkpoints:** `RunwayBoundary.to_dict()` now JSON-safe
   (Test O); `BoundaryState` constructor normalizes raw runway dicts with no
   alias (Test P); docs synced to 16/16 with old repair reports marked
   SUPERSEDED; rolling-step policy is single and consistent
   (`rolling_step >= freeze_horizon`); Phase 1 untouched.