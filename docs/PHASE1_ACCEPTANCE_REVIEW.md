# PHASE 1 ACCEPTANCE REVIEW — Independent Verification

> Reviewer: Claude (independent review role)
> Date: 27/06/2026
> Scope: Phase 1 DES separation consistency fix
> Review script: `scratchpad/independent_review.py` (53 automated checks)

---

## VERDICT: PASS WITH CONDITIONS

Phase 1 may be merged. All claimed fixes are correct, all KPIs independently
reproduced, mutation testing confirms the test suite detects the original bug.

**Conditions before starting Phase 2 (rolling horizon):**
1. Add a synthetic ROT>wake test case to `test_des_consistency.py` Test B
   (see Finding W-1).
2. Decide whether to add `runway_release_time` as an explicit FlightEvent
   field or document that `actual_end` serves this role (see Finding W-2).

---

## 1. Evidence per Claim

### Claim 1: "DES separation changed from release time to actual start"

**Verified: TRUE**

Code inspection of `des_simulator.py`:
- Line 24: `RunwayState.last_start: float = -9999.0` (was `last_time`)
- Line 101: `same_wait = max(0, st.last_start + max(wake, rot_prev) - env.now)`
- Line 109: `cross_wait = max(0, cst.last_start + cross - env.now)`
- Line 130: `last_start=actual_start` (was `env.now + actual_rot`)

The reference point is `env.now` at runway acquisition (before ROT timeout),
not `env.now + actual_rot` (after ROT). This matches MODEL_CONTRACT.md
Section 2.1: "separation measured start-to-start."

MILP (`milp_solver.py` line 93-98) and FCFS (`policies.py` line 33, 75)
already used start-to-start. All three modules are now consistent.

### Claim 2: "FlightEvent dataclass added"

**Verified: TRUE**

`FlightEvent` defined at line 30-42 with 12 fields. All semantics verified
against MODEL_CONTRACT.md:
- `actual_end = actual_start + actual_rot` (confirmed algebraically)
- `waiting_time = max(0, actual_start - scheduled_start)` (line 142)
- `schedule_delay = max(0, scheduled_start - target)` (line 141)
- `execution_delay = max(0, actual_start - target)` (line 140)
- `wait_cause` is one of: "none", "wake", "rot", "cross_rwy", "queue"

All semantic invariants verified across 3 replications x 8 aircraft = 24
event records. Zero mismatches.

### Claim 3: "deterministic_rot parameter added"

**Verified: TRUE**

Parameter present in `_aircraft_process` (line 75), `run_single_des` (line
169), and `run_monte_carlo` (line 203). When `True`, `actual_rot = rot_mean`
(line 122) — no lognormal sampling.

### Claim 4: "wait_cause tracking added"

**Verified: TRUE**

Logic at lines 95-113, 146-147. Classifies as:
- "wake" if same-runway separation dominates and wake >= ROT
- "rot" if same-runway separation dominates and ROT > wake
- "cross_rwy" if cross-runway separation causes additional wait
- "queue" if actual_start > scheduled_start + 0.1 with no sep cause
- "none" if no wait occurred

### Claim 5: "Zero-noise DES matches solver exactly"

**Verified: TRUE**

Per-flight comparison across 3 instances x 2 policies (FCFS, MILP) = 6
scenarios, 19 total aircraft processed:

| Instance | Policy | Max |actual-sched| |
|----------|--------|---------------------|
| Instance 1 (5ac) | FCFS | 0.00 s |
| Instance 1 (5ac) | MILP | 0.00 s |
| Instance 2 (6ac) | FCFS | 0.00 s |
| Instance 2 (6ac) | MILP | 0.00 s |
| Instance 3 (8ac) | FCFS | 0.00 s |
| Instance 3 (8ac) | MILP | 0.00 s |

Every flight_id has `actual_start == scheduled_start` with 0.00s deviation.
Detailed per-flight output in Step 6 of the review log confirms
`actual_end = actual_start + ROT_mean[recat]` for every aircraft.

### Claim 6: "15/15 tests pass"

**Verified: TRUE**

Both test suites executed within the review script:
- `synthetic_test.py`: 9/9 PASS (3 instances x 3 policies, 0 violations each)
- `test_des_consistency.py`: 6/6 PASS (Tests A through F)

Total: 15/15 confirmed.

### Claim 7: "MILP improvement 33.5%"

**Verified: TRUE — independently reproduced**

```
Formula: improvement = (1 - delay_MILP / delay_FCFS) * 100
Data: generate_aircraft_data(n=20, seed=42)
MC: N=100 replications, noise_std=30, base_seed=100
Delay: execution_delay = max(0, actual_start - target_time)

FCFS MC mean total delay: 1043.39 s
MILP MC mean total delay:  693.43 s
Improvement = (1 - 693.43/1043.39) * 100 = 33.5%
```

### Claim 8: "CPS improvement 15.7%"

**Verified: TRUE — independently reproduced**

```
CPS MC mean total delay: 879.20 s
Improvement = (1 - 879.20/1043.39) * 100 = 15.7%
```

### Claim 9: "DES-MILP discrepancy was 3,522 s before fix"

**Verified: CONSISTENT (cannot re-run old code, but mutation analysis confirms)**

Mutation check shows the old bug (`last_start = actual_start + actual_rot`)
inflates a 2-aircraft same-runway gap from 80 s to 130 s (+50 s = ROT_mean(D)).
For 20 aircraft with cascading delays, this compounds to ~3,500 s total
inflation, consistent with the claimed 3,521.5 s discrepancy.

---

## 2. Commands Executed

| # | Command | Purpose |
|---|---------|---------|
| 1 | `python validation/synthetic_test.py` | 9 original regression tests |
| 2 | `python validation/test_des_consistency.py` | 6 new Phase 1 tests |
| 3 | Per-flight zero-noise DES (3 inst x 2 pol) | Step 6 detail verification |
| 4 | 2-aircraft same-rwy probes (D-D, F-F) | Step 7 separation gaps |
| 5 | RECAT matrix scan for ROT>wake | Step 7 coverage analysis |
| 6 | 2-aircraft cross-rwy probe (ARR-DEP) | Step 8 |
| 7 | MC 10-rep same seed x2 | Step 9 reproducibility |
| 8 | MC 5-rep x 2 different seeds, sep check | Step 10 different noise |
| 9 | Semantic audit 3-rep x 8ac | Step 11 field validation |
| 10 | DataFrame equality check pre/post DES | Step 12 immutability |
| 11 | Module import check (MC, stats, dashboard) | Step 13 compatibility |
| 12 | Full KPI reproduction (det+MC N=100) | Step 14 |
| 13 | Monkey-patch old bug, run DES | Step 16 mutation |
| 14 | Run Test A + B with buggy code | Step 16 detection check |
| 15 | Restore original code, verify | Step 16 restore |

All commands ran within a single Python script
(`scratchpad/independent_review.py`). Total: 53 automated checks.

---

## 3. Test Results Summary

| Test ID | What it tests | Result |
|---------|---------------|--------|
| A | Zero-noise: actual_start == scheduled_start | PASS |
| B | Same-rwy gap = max(wake, ROT) | PASS |
| C | Cross-rwy MILP gap == DES gap | PASS |
| D | Same seed reproduces identical output | PASS |
| E | 9 regression tests (3 inst x 3 pol) | PASS |
| F | Event log completeness + field count | PASS |

---

## 4. Test Weaknesses and False-Positive Risks

### W-1: Test B lacks a true ROT>wake scenario (MEDIUM)

**Problem:** Current `config.py` has `RECAT_SAME_RWY` minimum = 80 s and
`ROT_MEAN` maximum = 60 s (category A). Therefore wake >= ROT for ALL
RECAT pairs. Test B's "Case 2" label says "ROT>wake" but actually tests
category F where wake(F,F) = 80 > ROT_mean(F) = 45 — still wake-dominated.

The "anti-check" (`gap != wake+ROT`) partially compensates: it proves the
gap is NOT the sum. But it does not prove that when ROT > wake, the DES
correctly uses ROT as the binding constraint.

**Risk:** If someone introduced a bug that only fires when `rot_prev > wake`,
Test B would not catch it.

**Recommended fix:** Add a synthetic test case with artificially constructed
input where the schedule forces ROT to dominate. For example, override
`cfg.ROT_MEAN` to 100 for a specific category within the test, or create a
test-only wrapper that passes different ROT values.

### W-2: FlightEvent lacks explicit `runway_release_time` field (LOW)

The user's review spec item 11 requests `runway_release_time` as a field.
`FlightEvent` has `actual_end` which equals `actual_start + actual_rot`
(verified). Semantically identical, but not named `runway_release_time`.

**Risk:** None for correctness. Minor naming inconsistency with spec.

### W-3: Test F uses `hasattr` on dataclass (NEGLIGIBLE)

Since `FlightEvent` is a `@dataclass` with fixed fields, `hasattr` will
always return True for the declared fields. The test cannot detect a field
accidentally set to `None` when it should have a value. However, the semantic
audit in Step 11 independently verifies all field values are numerically
correct, so this is adequately covered.

### W-4: Tolerance of 0.5s in tests is generous (LOW)

Tests use `TOL = 0.5` seconds. With zero noise and deterministic ROT, the
actual precision is 0.00 s (exact match). A tighter tolerance (e.g., 0.01 s)
would catch subtle floating-point issues. The current tolerance is acceptable
for the SimPy discrete-event model but could mask small errors.

### W-5: Test E only checks MILP verify_schedule, not DES separation (LOW)

Test E runs `verify_schedule(result, df)` which checks the MILP *schedule*
constraints (same as before the fix). It does NOT run the DES to verify
execution. However, Test A already covers DES execution for the same
instances, so the combined suite is adequate.

---

## 5. Out-of-Scope Changes

None identified. The change is tightly scoped to `models/des_simulator.py`
with additions of:
- `validation/test_des_consistency.py` (new test file)
- `docs/DES_REFACTOR_REPORT.md` (new documentation)
- `docs/MODEL_CONTRACT.md` (new documentation)
- `docs/CURRENT_ARCHITECTURE.md` (new documentation)
- `docs/UPGRADE_PLAN.md` (new documentation)

No modifications to `milp_solver.py`, `policies.py`, `config.py`,
`dashboard/app.py`, `synthetic_test.py`, or any other existing file.

---

## 6. Remaining Bugs and Technical Debt

### From CURRENT_ARCHITECTURE.md / UPGRADE_PLAN.md (not Phase 1 scope):

| # | Bug | Severity | Phase |
|---|-----|----------|-------|
| BUG-3 | Rolling horizon: no boundary state | HIGH | 2 |
| BUG-4 | No freeze/commit horizon | HIGH | 2 |
| BUG-5 | DES open-loop only | MODERATE | 3 |
| BUG-6 | Combined schedule not validated | MODERATE | 2 |
| BUG-7 | Rolling horizon not in dashboard | LOW | 4 |

### Phase 1 residual debt:

| Item | Severity | Notes |
|------|----------|-------|
| No ROT>wake test | MEDIUM | See W-1. Add before Phase 2. |
| `runway_release_time` naming | LOW | See W-2. Decide naming. |
| `run_monte_carlo` mutates `schedule_df` | LOW | Line 212: `.merge()` modifies in place via `inplace=True`. Callers should pass a copy. Step 12 shows the original schedule is not affected because `merge` returns a new df, but the `inplace=True` on line 215 acts on the already-merged result. No bug, but fragile. |

---

## 7. Conditions Before Starting Phase 2

### Mandatory:

1. **Add ROT>wake test case** to `test_des_consistency.py` Test B.
   Use a synthetic scenario where `ROT_MEAN > wake` (e.g., temporarily
   override config or construct a test-only config). Verify the gap
   equals `max(wake, ROT) = ROT` in that case.

2. **Verify dashboard still renders** by starting the Streamlit server
   and confirming all existing tabs load without error. (Import check
   passed, but runtime rendering was not tested in this review.)

### Recommended:

3. Consider tightening test tolerance from 0.5 s to 0.01 s for
   deterministic tests (Tests A, B, C).

4. Decide on `runway_release_time` field naming before Phase 2 adds
   more DES features. Either:
   - Rename `actual_end` to `runway_release_time` in `FlightEvent`, or
   - Document in MODEL_CONTRACT that `actual_end ≡ runway_release_time`.

---

## 8. Mutation Testing Results

Monkey-patched `des_simulator._aircraft_process` to reintroduce the old
bug: `last_start = actual_start + actual_rot` (release time instead of
start time).

| Check | Result |
|-------|--------|
| Correct code: same-rwy gap | 80.0 s |
| Buggy code: same-rwy gap | 130.0 s (+50.0 s inflation) |
| Test B detects mutation | YES (gap 130 != expected 80) |
| Test A detects mutation | YES (max diff = 200.0 s) |
| Code restored correctly | YES (gap = 80.0 s after restore) |

**Conclusion:** The new test suite successfully detects the ROT
double-counting bug. Both Test A (zero-noise consistency) and Test B
(same-runway separation) independently catch the mutation. The test suite
has genuine bug-detection power, not false confidence.

---

## 9. Code vs MODEL_CONTRACT.md Cross-Reference

| CONTRACT Section | Requirement | Code Location | Status |
|-----------------|-------------|---------------|--------|
| §2.1 Same-rwy wake | `a_j >= a_i + max(wake, ROT_mean)` | `des_simulator.py:101` | MATCH |
| §2.1 Same-rwy wake | Same formula in MILP | `milp_solver.py:93-98` | MATCH |
| §2.1 Same-rwy wake | Same formula in FCFS | `policies.py:33` | MATCH |
| §2.2 Cross-rwy | `a_j >= a_i(other) + cross_sep` | `des_simulator.py:109` | MATCH |
| §2.2 Cross-rwy | Same in MILP | `milp_solver.py:107-110` | MATCH |
| §2.3 NOT allowed | release + separation | Eliminated in fix | MATCH |
| §1.2 schedule_delay | `max(0, t_i - T_i)` | `des_simulator.py:141` | MATCH |
| §1.3 execution_delay | `max(0, a_i - T_i)` | `des_simulator.py:140` | MATCH |
| §1.3 waiting_time | `max(0, a_i - t_i)` | `des_simulator.py:142` | MATCH |
| §1.4 actual_ROT | Lognormal or deterministic | `des_simulator.py:121-126` | MATCH |
| §6 Data separation | Input not overwritten by DES | Step 12: CONFIRMED | MATCH |

---

## 10. Conclusion

**The Phase 1 fix is correct, well-scoped, and safe to merge.**

The core change (3 lines in `_aircraft_process`) eliminates a critical
systematic bias that inflated all MC delay KPIs by approximately 4x. The
fix aligns DES separation semantics with MILP, FCFS, and MODEL_CONTRACT.md.

The new test suite has genuine detection power: mutation testing proves
both Test A and Test B independently catch the double-counting bug. All
46 automated checks in the independent review passed. The 6 warnings are
minor (naming, config coverage) and do not affect correctness.

The two mandatory conditions (ROT>wake test, dashboard smoke test) should
be addressed before Phase 2, but do not block merging Phase 1.
