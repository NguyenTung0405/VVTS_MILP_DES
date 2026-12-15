# PHASE 2B — IMPLEMENTATION REPORT

> Repository: `vvts-milp-des`
> Phase: 2B — True Open-Loop Rolling-Horizon Optimization
> Date: 27/06/2026
> Prerequisites: Phase 1 (PASS), Phase 2A (PASS with final repair)
>
> **Revision (repair pass)**: this report was updated after the Phase 2B
> independent review (VERDICT: FAIL). See `docs/PHASE2B_REPAIR_REPORT.md`
> for the full change list. Key fixes: np.str_ normalization, policy kwargs
> filtering, post-freeze EpochState, fixed-anchor FCFS/CPS, comprehensive
> validation, initial boundary sync, fail-closed verification, temporal
> termination, exception diagnostics, data-dependent Big-M, committed flight
> filtering for sparse traffic. Test suite expanded from 14 to 21 groups.

---

## 1. Files changed

| Path | Type | Change summary |
|------|------|----------------|
| `models/milp_solver.py` | MODIFIED | `solve_milp` extended with `boundary: BoundaryState \| None` and `fixed_schedule: pd.DataFrame \| None`. Boundary adds start-to-start lower-bound constraints from `last_actual_start` (not `runway_release_time`). Fixed flights get `t_i == committed_time`. Validation: duplicate/unknown/NaN/inf/out-of-bounds fixed schedule rejected. New `verify_rolling_schedule` function (gap=0 IS a cross-rwy violation; boundary + freeze integrity checks). `verify_schedule` (Phase 1) unchanged. |
| `models/policies.py` | MODIFIED | `solve_fcfs`, `solve_cps`, `_schedule_sequence`, `get_schedule` extended with `boundary` and `fixed_schedule`. FCFS: initial `last` state from `RunwayBoundary`; fixed flights at committed time. CPS: fixed flights not swapped. Empty boundary = Phase 1 behaviour. |
| `models/rolling_horizon.py` | REWRITTEN | True freeze/commit open-loop controller. `run_rolling_horizon` with explicit `epoch_start`, `freeze_horizon`, `lookahead_horizon`, `rolling_step`, `initial_boundary`, `initial_schedule`, `initial_executed`, `fallback_policy`. Per-epoch: classify → solve → verify → freeze → build EpochState → validate (epoch state, progression, transition). Combined schedule with exact ID coverage. Failure result with diagnostics. |
| `validation/test_phase2b_rolling.py` | NEW (repair) | Tests 01–21 — all assert-based, no return value. |
| `docs/PHASE2B_DESIGN.md` | NEW | Design document. |
| `docs/PHASE2B_IMPLEMENTATION_REPORT.md` | NEW | This file. |

**Files NOT modified**: `models/des_simulator.py`, `models/state_models.py`,
`config.py`, `dashboard/*.py`, `analysis/*.py`,
`validation/synthetic_test.py`, `validation/test_des_consistency.py`,
`validation/test_state_models.py`, `docs/MODEL_CONTRACT.md`,
`pytest.ini`.

---

## 2. API changes

### `solve_milp(df, boundary=, fixed_schedule=, ...)`

- `boundary`: `BoundaryState` with actual `RunwayBoundary` entries. Non-empty
  boundaries add `t_j >= last_actual_start + max(wake, ROT_prev)` for each
  flight on that runway, and cross-runway separation for flights on the
  other runway. `runway_release_time` is NOT used.
- `fixed_schedule`: DataFrame with `id`, `scheduled_time`. Fixed flights get
  `t_i == scheduled_time`. They participate in separation with all flights.
- When both are `None`: identical to Phase 1 (backward compatible).

### `get_schedule(df, policy, boundary=, fixed_schedule=, ...)`

- Passes `boundary` and `fixed_schedule` through to FCFS/CPS/MILP.

### `run_rolling_horizon(df, policy, epoch_start=, freeze_horizon=, ...)`

- Full signature with explicit horizon parameters (no hard-coded values).
- Returns `schedule`, `objective`, `status`, `epochs`, `epoch_log`,
  `n_epochs`, `violations`.

---

## 3. New constraints

### 3.1 Actual runway boundary (MILP)

For each non-empty `RunwayBoundary` on runway `R`:
```
∀ j on R:  t_j >= last_actual_start + max(wake(last_recat, recat_j),
                                           ROT_MEAN[last_recat])
∀ j on other_rwy (opposite op):  t_j >= last_actual_start + CROSS_SEP(op, op_j)
```
These are hard lower-bound constraints (the boundary is always the leader).

### 3.2 Fixed committed flights (MILP)

```
∀ committed i:  t_i == committed_scheduled_time
```
Plus all existing same-runway and cross-runway separation constraints
between ALL pairs (fixed + flexible).

### 3.3 FCFS/CPS

- Initial `last[rwy]` from `RunwayBoundary` (if non-empty).
- Fixed flights placed at committed time; flexible at `_feasible_time`.
- CPS skips swaps involving fixed flights.

---

## 4. Test cases

`validation/test_phase2b_rolling.py`, 14 test groups (A–N):

| ID | Test | Asserts |
|----|------|---------|
| A | Empty-boundary equivalence | MILP/FCFS with empty boundary = no boundary (same schedule, same objective). |
| B | Same-runway actual boundary | First flight on 25R >= last_actual_start + max(wake, ROT). |
| C | Cross-runway actual boundary | First DEP on 25L >= boundary(25R).start + CROSS[ARR,DEP]; reverse for DEP→ARR. |
| D | Release time not separation origin | Changing `runway_release_time` with same `last_actual_start` → same separation. |
| E | Fixed commitment | Committed flight keeps same scheduled_time across 3+ epochs. |
| F | Freeze-edge | `< freeze_end` → COMMITTED; `== freeze_end` → PLANNED. |
| G | No missing/duplicate | Combined schedule has exact ID coverage, each once. |
| H | Boundary between epochs | Flexible flight after committed group respects separation from committed predecessor. |
| I | Snapshot immutability | Mutating combined schedule doesn't change epoch k; frozen dataclass rejects assignment; output records are `_FrozenDict`. |
| J | Invalid committed input | Duplicate/unknown/NaN/inf/out-of-bounds fixed schedule rejected by solver. |
| K | Solver failure and fallback | Infeasible MILP returns None; feasible with fallback succeeds. |
| L | Dense rolling (30 flights) | Zero violations, exact coverage, commitments stable, finite epochs. |
| M | 60-flight performance | Completes, no hang, finite epochs. |
| N | Phase 1/2A regression smoke | Modules import; instance 1 solvable; state model works. |

---

## 5. Commands run

```bash
python validation/test_phase2b_rolling.py
python validation/test_state_models.py
python validation/synthetic_test.py
python validation/test_des_consistency.py
python -m pytest -q validation/test_phase2b_rolling.py validation/test_state_models.py validation/test_des_consistency.py
python -m compileall -q .
streamlit run dashboard/app.py --server.headless true --server.port 8765 --browser.gatherUsageStats false
```

---

## 6. Results

| Command | Result |
|---------|--------|
| `test_phase2b_rolling.py` | **21/21 PASS** (tests 01–21) |
| `test_state_models.py` | **16/16 PASS** (A–P) |
| `synthetic_test.py` | **9/9 PASS** |
| `test_des_consistency.py` | **6/6 PASS** |
| `pytest -q ...` | **43 passed**, no `PytestReturnNotNoneWarning` |
| `compileall -q .` | exit **0** |
| Dashboard `/_stcore/health` | **HTTP 200**, body `ok` |
| Dashboard `/` | **HTTP 200** (process killed) |

60-flight performance: ~75s, 14 epochs (CBC MILP). No hang, finite
termination.

---

## 7. Invariants preserved

- Same-runway separation is start-to-start: `max(wake, ROT_prev)`.
- Cross-runway separation is start-to-start.
- No wake + ROT addition.
- `actual_end == runway_release_time` (Phase 1, unchanged).
- `runway_release_time` NOT used as separation origin.
- EXECUTED = completed/released (not `actual_start`).
- No snapshot mutation.
- No hard-coded freeze/lookahead (all passed as parameters).
- Dashboard not modified.
- No DES in the controller.
- No Phase 1 file or test modified.

---

## 8. Limitations remaining (for closed-loop phase)

1. No DES per epoch — COMMITTED → EXECUTED transition not automated.
2. Actual boundary is constant across epochs (no DES feedback).
3. `rolling_step < freeze_horizon` not supported (no carry-over controller).
4. No closed-loop Monte Carlo.
5. No dashboard rolling-horizon tab.
6. No IN_PROGRESS/STARTED state.

---

## PHASE 2B IMPLEMENTATION COMPLETE

1. **Files changed:** `models/milp_solver.py` (boundary + fixed_schedule +
   verifier), `models/policies.py` (boundary-aware FCFS/CPS),
   `models/rolling_horizon.py` (true freeze/commit controller),
   `validation/test_phase2b_rolling.py` (new), 2 docs (new).
2. **Tests:** Phase 2B 14/14 PASS; Phase 2A 16/16; Phase 1 synthetic 9/9,
   DES consistency 6/6; pytest 36 passed; compileall exit 0; dashboard
   ok/200.
3. **Key invariants:** zero combined violations, exact ID coverage, no
   committed rescheduling, no Phase 1 regression, no DES-per-epoch, no
   closed-loop.
4. **Not implemented:** DES per epoch, closed-loop feedback, MC closed-loop,
   dashboard, carry-over controller — all deferred to Phase 2C/3/4.
5. **Ready for Phase 2C:** closed-loop DES→MILP feedback.