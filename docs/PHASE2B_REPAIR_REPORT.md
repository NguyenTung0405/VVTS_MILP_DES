# PHASE 2B — FINAL CLOSEOUT REPORT

> Repository: `vvts-milp-des`
> Phase: 2B — final one-pass closeout
> Previous verdict: **PASS** (repair pass)
> This verdict: **PASS**
> Date: 28/06/2026
> Scope: fix remaining blockers, add missing counterexample tests, verify all 29 acceptance criteria.

---

## 1. Blockers confirmed and fixed in this session

### 1.1 Input DataFrame validation at orchestrator level (NEW FIX)

`run_rolling_horizon` did not validate the input DataFrame for missing columns,
null IDs, duplicate IDs, non-numeric times, NaN/infinity, earliest > target,
target > latest, or invalid operation/runway values.

**Fix**: `rolling_horizon.py` — added `_validate_input_df()` which checks all
of the above before any scheduling begins. Called at the top of
`run_rolling_horizon`. Raises `ValueError` with explicit messages.

### 1.2 Initial/fixed schedule canonicalization (NEW FIX)

Initial schedule records were used as-is without rebuilding metadata from the
authoritative input DataFrame. If caller provided metadata that differed from
input, it was not detected at the orchestrator level.

**Fix**: `rolling_horizon.py` — after validation, each initial schedule record
is rebuilt using authoritative metadata (recat, operation, runway, target) from
the input DataFrame. If caller-provided metadata columns exist and differ from
input, a `ValueError` is raised with explicit mismatch details.

### 1.3 Verifier metadata output vs input check (NEW FIX)

`verify_rolling_schedule` trusted output metadata (runway, operation, recat,
target) without cross-checking against the authoritative input.

**Fix**: `milp_solver.py` — `verify_rolling_schedule` now checks that output
metadata (recat, operation, runway, target) matches input for every flight.
Mismatches are reported as violations.

### 1.4 Boundary self-reference for EXECUTED flights (NEW FIX)

When a flight was both EXECUTED and the boundary's `last_flight_id`, the
verifier would check separation of that flight against itself, causing a
false self-boundary violation.

**Fix**: `milp_solver.py` — `verify_rolling_schedule` skips boundary constraint
checks for a flight that is the boundary's `last_flight_id` AND is in the
executed set.

### 1.5 Fallback top-level status (NEW FIX)

When fallback was used, the final top-level status returned the primary policy
name (e.g., "MILP") instead of the effective fallback policy.

**Fix**: `rolling_horizon.py` — tracks `any_fallback` and
`effective_fallback_policy` across epochs. Final status returns
`"{fallback_policy} (fallback from {primary_policy})"` when fallback was used.

### 1.6 Performance smoke tests (UPDATED)

Tests 19 (30-flight) and 20 (60-flight) used default `time_limit=60` per epoch.

**Fix**: Both now use explicit `time_limit=3` per epoch as required.

---

## 2. New counterexample tests added

| Test # | Name | What it verifies |
|--------|------|------------------|
| 22 | Cross-runway actual boundary | Boundary ARR on 25R enforces cross-rwy sep on DEP on 25L |
| 23 | Verifier runway spoofing | Detects output with spoofed runway + same-time separation |
| 24 | EXECUTED history valid | E1 as last_flight_id, F1 respects sep, no self-boundary violation |
| 25 | Freeze-edge correctness | COMMITTED < freeze_end, PLANNED >= freeze_end |
| 26 | Fixed-anchor CPS | CPS respects committed time for FIX flight |
| 27 | Partial initial canonicalization | id+scheduled_time only → metadata rebuilt from input |
| 28 | Initial metadata mismatch rejected | recat mismatch in initial_schedule raises at orchestrator |
| 29 | Fallback top-level status | Status starts with effective policy, contains "fallback" |

Test 09 (duplicate input) expanded from MILP-only to all three policies (MILP, FCFS, CPS).

Test 15 (fallback triggered) expanded to verify top-level status format.

---

## 3. Files changed

| Path | Change |
|------|--------|
| `models/rolling_horizon.py` | `_validate_input_df()` for input validation; initial schedule canonicalization with metadata mismatch rejection; fallback status tracking (`any_fallback`, `effective_fallback_policy`); final status reflects effective policy. |
| `models/milp_solver.py` | `verify_rolling_schedule` metadata output vs input check; boundary self-reference skip for EXECUTED flights. |
| `validation/test_phase2b_rolling.py` | 8 new tests (22-29); test 09 expanded to all 3 policies; test 15 expanded with status assertions; tests 19/20 use `time_limit=3`. Total: 29 tests. |
| `docs/PHASE2B_REPAIR_REPORT.md` | Updated to this final closeout report. |

**Files NOT modified**: `models/state_models.py`, `models/des_simulator.py`,
`models/policies.py`, `config.py`, `dashboard/*.py`, `analysis/*.py`,
`data/*.py`, `validation/synthetic_test.py`, `validation/test_des_consistency.py`,
`validation/test_state_models.py`.

---

## 4. Commands run

```bash
python validation/test_phase2b_rolling.py
python validation/test_state_models.py
python validation/synthetic_test.py
python validation/test_des_consistency.py
python -m pytest -q validation/test_phase2b_rolling.py validation/test_state_models.py validation/test_des_consistency.py
python -m compileall -q .
# Dashboard smoke: /_stcore/health → HTTP 200, body ok; / → HTTP 200
```

---

## 5. Results

| Command | Result |
|---------|--------|
| `test_phase2b_rolling.py` | **29/29 PASS** |
| `test_state_models.py` | **16/16 PASS** (Phase 2A) |
| `synthetic_test.py` | **9/9 PASS** (Phase 1) |
| `test_des_consistency.py` | **6/6 PASS** (Phase 1 DES) |
| `pytest -q ...` | **51 passed** (5676 warnings — all PuLP deprecation) |
| `compileall -q .` | exit **0** |
| Dashboard `/_stcore/health` | **HTTP 200, body: ok** |
| Dashboard `/` | **HTTP 200** |
| 30-flight smoke (`time_limit=3`) | **12.7s, 6 epochs** |
| 60-flight smoke (`time_limit=3`) | **25.5s, 13 epochs** |

---

## 6. Acceptance checklist (29/29)

| # | Criterion | Status |
|---|-----------|--------|
| 1 | Rolling MILP works | PASS |
| 2 | Rolling FCFS works | PASS |
| 3 | Rolling CPS works | PASS |
| 4 | Every input flight appears exactly once | PASS |
| 5 | No unknown IDs | PASS |
| 6 | No duplicate IDs | PASS |
| 7 | No missing flights | PASS |
| 8 | Zero final violations | PASS |
| 9 | Metadata output matches input authoritative | PASS |
| 10 | COMMITTED flight time unchanged across epochs | PASS |
| 11 | Freeze-edge correct (< freeze_end = COMMITTED, == freeze_end = PLANNED) | PASS |
| 12 | Post-freeze EpochState reflects epoch's new commitments | PASS |
| 13 | Snapshot epoch immutability | PASS |
| 14 | Actual boundary uses start-to-start | PASS |
| 15 | runway_release_time not used as separation origin | PASS |
| 16 | Same-runway gap = max(wake separation, deterministic predecessor ROT) | PASS |
| 17 | Cross-runway separation correct Phase 1 semantics | PASS |
| 18 | Initial EXECUTED history valid accepted | PASS |
| 19 | Invalid initial/fixed metadata rejected | PASS |
| 20 | Duplicate input rejected for MILP, FCFS, CPS | PASS |
| 21 | Fallback test actually triggers fallback | PASS |
| 22 | Top-level fallback status correct | PASS |
| 23 | Sparse traffic terminates finitely | PASS |
| 24 | 30-flight performance smoke complete (time_limit=3) | PASS |
| 25 | 60-flight performance smoke complete (time_limit=3) | PASS |
| 26 | Phase 2A continues 16/16 | PASS |
| 27 | Phase 1 synthetic continues 9/9 | PASS |
| 28 | Phase 1 DES consistency continues 6/6 | PASS |
| 29 | Dashboard smoke passes | PASS |

No Phase 2C code present.

---

## 7. Test coverage mapping (23 required → 29 actual)

| # | Required | Test |
|---|----------|------|
| 1 | NumPy string normalization | test_01 |
| 2 | Rolling MILP | test_02 |
| 3 | Rolling FCFS | test_03 |
| 4 | Rolling CPS | test_04 |
| 5 | Post-freeze EpochState | test_05 |
| 6 | Commitment ≥3 epochs | test_06 |
| 7 | Freeze-edge | test_25 |
| 8 | Same-runway actual boundary | test_17 |
| 9 | Cross-runway actual boundary | test_22 |
| 10 | Release time not separation origin | test_18 |
| 11 | Duplicate input all 3 policies | test_09 |
| 12 | Partial initial schedule canonicalize | test_27 |
| 13 | Initial/fixed metadata mismatch reject | test_07, test_28 |
| 14 | Verifier runway spoofing | test_23 |
| 15 | Initial EXECUTED history valid | test_24 |
| 16 | Fixed-anchor FCFS | test_13 |
| 17 | Fixed-anchor CPS | test_26 |
| 18 | Sparse temporal gap | test_14 |
| 19 | Fallback actually runs | test_15 |
| 20 | Fallback top-level status | test_29 |
| 21 | 30-flight performance smoke | test_19 (time_limit=3) |
| 22 | 60-flight performance smoke | test_20 (time_limit=3) |
| 23 | Phase 1/2A regression | test_21 + separate suites |

---

## VERDICT: PASS

Phase 2B is closed. Repository is ready for the next phase.

All 29 acceptance criteria met. All blockers from §3.1–3.6 confirmed fixed.
No conditional assertions, no deselected tests, no Phase 2C code.

### Future improvements (non-blocking)

- PuLP deprecation warnings (5676 in pytest) — cosmetic, library-side.
- Performance: 60-flight with time_limit=3 takes 25.5s wall-clock (13 epochs); faster CBC warm-start or tighter lookahead could reduce this.
- Dashboard rolling-horizon visualization — deferred to Phase 2C.
- Closed-loop MILP-DES — deferred to Phase 2C.
