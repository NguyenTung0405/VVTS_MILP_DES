# DES REFACTOR REPORT — Phase 1: Separation Consistency Fix

> Date: 27/06/2026
> Scope: `models/des_simulator.py` — BUG-1 and BUG-2

---

## 1. Problem Statement

The DES simulator computed wake and cross-runway separation from the
**runway release time** (end of ROT), while the MILP solver uses
**start-to-start** separation. This caused ROT to be double-counted
in the DES, systematically inflating all Monte Carlo delay KPIs.

### Root Cause

```python
# BEFORE (incorrect)
rwy_state[rwy_key].last_time = env.now + actual_rot   # release time

# Separation check added wake ON TOP of release time:
same_wait = max(0, last_time + max(wake, rot) - env.now)
# Effective gap = actual_ROT + max(wake, ROT)   ← double-counting
```

### Correct Semantics (MODEL_CONTRACT.md)

RECAT-EU wake values represent **threshold-to-threshold** timing
(converted from NM at 140 kts approach speed). Separation is measured
from when the leader **starts** using the runway, not when it clears.

```
CORRECT: a_j >= a_i + max(wake, ROT_mean)      (start-to-start)
WRONG:   a_j >= r_i + max(wake, ROT_mean)      (release + separation)
```

---

## 2. Fix Applied

**File modified:** `models/des_simulator.py`

### Changes

| Component | Before | After |
|-----------|--------|-------|
| `RunwayState.last_time` | `env.now + actual_rot` (release) | `RunwayState.last_start = env.now` (start) |
| Same-rwy separation | `st.last_time + max(wake, rot)` | `st.last_start + max(wake, rot)` |
| Cross-rwy separation | `cst.last_time + cross` | `cst.last_start + cross` |
| Event log | Not tracked | `FlightEvent` dataclass per aircraft |
| ROT mode | Always stochastic | `deterministic_rot` parameter added |
| Wait cause | Not tracked | `wait_cause` field ("none"/"wake"/"rot"/"cross_rwy"/"queue") |

### Files NOT Modified

- `models/milp_solver.py` — already correct (start-to-start)
- `models/policies.py` — already correct (start-to-start)
- `config.py` — separation values unchanged
- `dashboard/app.py` — no changes needed
- `validation/synthetic_test.py` — existing tests still pass

---

## 3. Before / After KPI Comparison

### 3.1 Deterministic (solver output, unchanged)

| Policy | Total Delay |
|--------|-------------|
| FCFS   | 983.0 s     |
| CPS-3  | 818.0 s     |
| MILP   | 458.0 s     |

These are MILP/FCFS/CPS outputs — not affected by the DES fix.

### 3.2 Zero-Noise DES (deterministic ROT, noise=0)

| Policy | Before Fix | After Fix | Discrepancy |
|--------|-----------|-----------|-------------|
| FCFS   | 3 979.5 s | **983.0 s**   | 0.0 s (exact match) |
| MILP   | 3 979.5 s | **458.0 s**   | 0.0 s (exact match) |

**Before fix:** DES zero-noise delay was 3 979.5 s for both FCFS and MILP —
a 3 521 s discrepancy from the MILP objective (458 s). This proved the
double-counting: every aircraft accumulated ~50 s of spurious ROT-based delay.

**After fix:** DES zero-noise delay exactly matches the solver output.
This confirms separation semantics are now consistent.

### 3.3 Monte Carlo (20 aircraft, N=100, σ=30 s, base_seed=100)

| KPI | Before Fix | After Fix |
|-----|-----------|-----------|
| **FCFS total delay** | 4 260.6 ± CI s | **1 043.4 ± 17.3 s** |
| **CPS total delay** | — | **879.2 ± 17.4 s** |
| **MILP total delay** | 3 950.4 ± CI s | **693.4 ± 35.5 s** |
| **CPS improvement** | — | **15.7%** |
| **MILP improvement** | 7.3% | **33.5%** |

### 3.4 Explanation of Changes

1. **Total delays dropped ~4×**: The old DES inflated each aircraft's
   effective separation by one ROT (~50 s). With 20 aircraft, this
   cascaded through the schedule, compounding delays.

2. **MILP improvement increased from 7.3% → 33.5%**: The old bug
   inflated both FCFS and MILP delays roughly equally (both added ~50 s
   per aircraft). Since MILP's optimization benefit was relatively small
   compared to the inflated baseline, the percentage improvement was
   severely understated. After the fix, the true gap is visible.

3. **FCFS and MILP now differentiate clearly**: Before, DES delays
   overwhelmed the solver's optimization, making all policies look
   similar. After the fix, MILP's ability to reorder and compress the
   schedule is clearly reflected in the MC results.

---

## 4. Acceptance Tests

### New Test Suite: `validation/test_des_consistency.py`

| Test | Description | Status |
|------|-------------|--------|
| **A** | Zero-noise: actual_start == scheduled_start (3 instances × 2 policies) | **PASS** |
| **B** | Same-runway gap = max(wake, ROT), NOT wake + ROT | **PASS** |
| **C** | Cross-runway DES gap == MILP gap (both directions) | **PASS** |
| **D** | Same seed → identical event logs and KPIs | **PASS** |
| **E** | Existing regression (3 instances × 3 policies, 0 violations) | **PASS** |
| **F** | Event log completeness (all fields, all aircraft, all reps) | **PASS** |

**Result: 6/6 PASS**

### Existing Test Suite: `validation/synthetic_test.py`

All 9 original tests (3 instances × 3 policies) remain **PASS**.

---

## 5. Probe Verification (manual)

| Probe | Expected | Actual | Status |
|-------|----------|--------|--------|
| D-D same-runway gap | 80.0 s | 80.0 s | PASS |
| D-D same-runway delay | 0.0 s | 0.0 s | PASS |
| ARR→DEP cross-runway gap | 60.0 s | 60.0 s | PASS |
| DEP→ARR cross-runway gap | 45.0 s | 45.0 s | PASS |

---

## 6. Impact on Thesis Results

The Phase 1 fix is prerequisite for all downstream analysis:

- **Chapter results using MC KPIs must use the fixed DES.** Any prior
  MC numbers are invalid due to systematic upward bias.
- **MILP improvement is now 5× larger** (33.5% vs 7.3%) — this better
  reflects the optimization's true value.
- **Deterministic results are unaffected** — solver outputs are valid
  regardless of the DES fix.
- **CPS-3 improvement (15.7%)** is now visible — previously masked by
  the inflated baseline.

---

## 7. Open Items (Phase 2+)

- **BUG-3**: Rolling horizon boundary state — deferred to Phase 2
- **BUG-4**: Freeze/commit horizon — deferred to Phase 2
- **BUG-5**: Closed-loop DES→MILP feedback — deferred to Phase 3
