# UPGRADE PLAN — MILP-DES v2 → v3

> Version: 1.0 — 27/06/2026
> Purpose: Phased upgrade to closed-loop rolling-horizon MILP-DES
> Prerequisite documents: MODEL_CONTRACT.md, CURRENT_ARCHITECTURE.md

---

## 1. Executive Summary

The current v2 system has a working MILP solver, DES simulator, and
dashboard. Three bugs prevent it from producing correct stochastic
results, and three architectural gaps prevent closed-loop rolling-horizon
operation.

**Bugs to fix:**
1. DES computes separation from runway release time (BUG-1, BUG-2) — inflates all MC delays
2. Rolling horizon has no boundary state (BUG-3) — produces constraint violations
3. No freeze horizon (BUG-4) — greedy partitioning instead of true rolling optimization

**Architecture to add:**
- Boundary state passing between windows
- Freeze / commit mechanism
- Closed-loop DES→MILP feedback
- Event log per DES replication
- Dashboard integration for rolling horizon

**Principle:** Minimal targeted changes. Reuse existing solver, policy
dispatcher, chart library, and KPI computation. No full rewrite.

---

## 2. Severity Classification

| # | Bug | Severity | Phase | Affects |
|---|-----|----------|-------|---------|
| BUG-1 | DES same-rwy sep from release time | **CRITICAL** | 1 | All MC KPIs biased |
| BUG-2 | DES cross-rwy sep from release time | **CRITICAL** | 1 | All MC KPIs biased |
| BUG-3 | Rolling horizon: no boundary state | **HIGH** | 2 | 10+ violations in combined schedule |
| BUG-4 | No freeze / commit horizon | **HIGH** | 2 | Greedy partitioning, suboptimal |
| BUG-5 | DES open-loop only | **MODERATE** | 3 | Cannot validate closed-loop benefits |
| BUG-6 | Combined schedule not validated | **MODERATE** | 2 | Silent constraint violations |
| BUG-7 | Rolling horizon not in dashboard | **LOW** | 4 | Feature gap only |

---

## 3. Phase 1 — Fix MILP-DES Separation Consistency

### Goal

A valid deterministic schedule must be executed by DES with zero
additional delay when noise=0 and ROT is deterministic.

### Root Cause

`RunwayState.last_time` is set to `env.now + actual_rot` (release time).
Separation checks then add `max(wake, ROT)` on top of this, effectively
double-counting ROT.

### Fix

Change `RunwayState` to track **start time** separately from release:

```python
@dataclass
class RunwayState:
    last_start: float = -9999.0    # when last aircraft BEGAN using runway
    last_release: float = -9999.0  # when last aircraft FINISHED (for SimPy resource)
    last_recat: str = "D"
    last_op: str = "ARR"
```

Update `_aircraft_process()`:
- Same-runway separation: `same_wait = max(0, st.last_start + max(wake, rot) - env.now)`
- Cross-runway separation: `cross_wait = max(0, cst.last_start + cross - env.now)`
- Record: `st.last_start = env.now` (before ROT), `st.last_release = env.now + actual_rot`

SimPy Resource (capacity=1) continues to handle physical exclusion.

### Add Event Log

Each `_aircraft_process` records a structured event:

```python
@dataclass
class FlightEvent:
    flight_id: str
    operation: str
    runway: str
    scheduled_start: float
    actual_start: float
    actual_end: float
    target_time: float
    actual_rot: float
    waiting_time: float       # max(0, actual_start - scheduled_start)
    schedule_delay: float     # max(0, scheduled_start - target_time)
    execution_delay: float    # max(0, actual_start - target_time)
    wait_cause: str           # "none" | "wake" | "cross_rwy" | "queue" | "early_eta"
```

### Files to Modify

| File | Change |
|------|--------|
| `models/des_simulator.py` | Fix RunwayState, fix separation checks, add FlightEvent, add event log to SimStats and MC return |
| `config.py` | No change needed (separation values stay the same) |
| `models/policies.py` | No change (already uses start-to-start correctly) |
| `models/milp_solver.py` | No change (already uses start-to-start correctly) |

### New Tests

**A. Zero-noise consistency test:**
- Use a valid deterministic schedule (from MILP)
- Set ETA noise = 0, use deterministic ROT (= ROT_MEAN, no lognormal)
- Assert: `actual_start == scheduled_start` within 0.1s tolerance for all aircraft
- Assert: 0 separation violations

**B. Same-runway separation test:**
- 2 aircraft on same runway
- Case 1: wake(D,D)=80 > ROT_mean(D)=50 → gap should be 80s, not 130s
- Case 2: wake(F,F)=80 > ROT_mean(F)=45 → gap should be 80s
- Assert: gap == max(wake, ROT), NOT wake + ROT

**C. Cross-runway separation test:**
- 1 ARR on 25R, 1 DEP on 25L
- MILP schedules DEP at ARR + 60s
- Assert: DES actual_start(DEP) == scheduled_start(DEP) (no extra delay)

**D. Reproducibility test:**
- Same seed → identical event log and KPIs across two runs

**E. Regression test:**
- All 3 existing synthetic instances still PASS

### Acceptance Criteria

| Criterion | Metric |
|-----------|--------|
| Zero-noise match | `abs(actual_start - scheduled_start) < 0.1` for all aircraft |
| No double-counting | DES gap == `max(wake, ROT)`, not `ROT + max(wake, ROT)` |
| Cross-rwy consistent | DES cross-rwy gap matches MILP cross-rwy gap |
| Regression | 9/9 existing tests PASS |
| Event log | Every MC replication produces complete event log |
| Seed determinism | Two identical runs produce identical output |

### Post-fix Analysis

After fixing, re-run the 20-aircraft sample and compare KPIs before/after.
Document the change in `docs/DES_REFACTOR_REPORT.md`:
- Before: MILP improvement was X% (understated due to inflated DES delays)
- After: MILP improvement is Y% (correct, larger improvement visible)
- Explanation: ROT was double-counted, inflating baseline and MILP equally
  but reducing the relative gap

---

## 4. Phase 2 — True Rolling Horizon with Boundary State

### Goal

Combined schedule from rolling horizon has 0 constraint violations.
Committed flights are never re-scheduled.

### Design

**`BoundaryState` dataclass:**

```python
@dataclass
class BoundaryState:
    last_arr_start: float = -9999.0
    last_arr_recat: str = "D"
    last_dep_start: float = -9999.0
    last_dep_recat: str = "D"
    committed: list[dict] = field(default_factory=list)
```

**Modified rolling horizon loop:**

```
boundary = BoundaryState()

for each epoch:
    1. Select aircraft with target in [t_epoch, t_epoch + window)
       AND not yet committed
    2. Include boundary state as constraints for MILP
    3. Solve MILP(window_df, boundary=boundary)
    4. Commit flights in [t_epoch, t_epoch + slide) — freeze zone
    5. Update boundary from last committed ARR and DEP
    6. Advance: t_epoch += slide

After all epochs: verify_schedule(combined)
```

### Files to Modify

| File | Change |
|------|--------|
| `models/rolling_horizon.py` | Major: add BoundaryState, freeze logic, post-stitch verify |
| `models/milp_solver.py` | Add `boundary: BoundaryState = None` parameter; add initial constraints for first aircraft on each runway |
| `models/policies.py` | Add `initial_state` parameter to `_feasible_time()` and `solve_fcfs()` |
| `config.py` | Add `FREEZE_RATIO = 0.25` (or derive from slide/window) |

### New Tests

**F. Boundary state test:**
- 30+ aircraft, window=400s, slide=100s
- Assert: 0 violations in combined schedule (currently 10)

**G. Freeze integrity test:**
- Track committed flights across windows
- Assert: committed flight's `scheduled_start` never changes

**H. Boundary constraint test:**
- First aircraft in window 2 respects separation from last committed
  aircraft in window 1

### Acceptance Criteria

| Criterion | Metric |
|-----------|--------|
| Zero violations | `verify_schedule(combined)` returns empty list |
| Freeze holds | No committed flight is re-scheduled |
| Boundary respected | First-in-window gap >= required separation |
| Performance | 60-aircraft solve completes in < 120s total |

---

## 5. Phase 3 — Closed-Loop MILP-DES Integration

### Goal

DES executes one epoch of the schedule, feeds actual state back to
MILP for re-optimization of remaining flights.

### Design

**New module: `models/closed_loop.py`**

```python
def run_closed_loop(df, policy, window, slide, noise_std, seed):
    """
    Full closed-loop: MILP → DES(1 epoch) → feedback → repeat.
    Returns combined event log and KPIs.
    """
```

**New DES function: `run_epoch()`**

```python
def run_epoch(env, schedule_df, rwy_state, epoch_end, noise_map, seed):
    """
    Execute DES until epoch_end. Return:
    - executed flights (actual times)
    - updated runway state
    - pending flights (not yet executed)
    """
```

### Closed-loop flow

```
for epoch in range(n_epochs):
    1. milp_schedule = solve_milp(pending_flights, boundary=actual_state)
    2. freeze flights in [t_epoch, t_epoch + slide)
    3. actual_state = run_epoch(milp_schedule, rwy_state, t_epoch + slide)
    4. Move executed flights from pending to done
    5. Update boundary from actual execution
    6. t_epoch += slide
```

### Monte Carlo for closed-loop

Each replication runs the entire closed-loop sequence with a different
noise seed. This means MILP is re-solved at every epoch for every
replication — computationally expensive but necessary for correct
closed-loop MC analysis.

**Optimization:** Cache MILP solutions when noise doesn't change the
set of flights in the window (most replications). Only re-solve when
a flight's actual arrival order changes due to noise.

### Files to Create/Modify

| File | Change |
|------|--------|
| `models/closed_loop.py` | **NEW**: Closed-loop orchestrator |
| `models/des_simulator.py` | Add `run_epoch()` function |
| `analysis/monte_carlo.py` | Add `run_closed_loop_mc()` |

### Acceptance Criteria

| Criterion | Metric |
|-----------|--------|
| Closed-loop works | Completes without error for 20 aircraft, 100 reps |
| Better under noise | Closed-loop delay < open-loop delay in >70% of reps (high noise) |
| Consistent low noise | Closed-loop ≈ open-loop at noise=0 (sanity) |
| All separations | Event log shows 0 violations in all replications |

---

## 6. Phase 4 — Dashboard Integration

### Goal

Dashboard supports rolling horizon visualization and (optionally)
closed-loop results.

### Changes

**Tab 2 — Optimization:** Add toggle "Single solve / Rolling horizon"
- Rolling horizon mode shows per-window table from `result["windows"]`
- Gantt chart marks window boundaries with vertical lines
- Highlights freeze zone (shaded) vs flexible zone

**Tab 6 — Rolling Horizon (new):**
- Per-window KPI breakdown table
- Rolling Gantt with boundary state annotations
- Combined schedule verification status

**Tab 7 — Closed Loop (new, if Phase 3 complete):**
- Epoch-by-epoch progression chart
- Actual vs scheduled comparison
- Feedback effect visualization (how much did re-optimization help?)

### Files to Modify

| File | Change |
|------|--------|
| `dashboard/app.py` | Add tab 6, optional tab 7, rolling horizon toggle in tab 2 |
| `dashboard/charts.py` | Add per-window timeline chart |
| `dashboard/gantt.py` | Add window boundary + freeze zone visualization |

### Acceptance Criteria

| Criterion | Metric |
|-----------|--------|
| No render errors | All tabs render without Python errors |
| Rolling Gantt | Window boundaries visible, freeze zones shaded |
| KPI table | Per-window KPIs displayed correctly |

---

## 7. Phase 5 — Documentation and Final Validation

### Documents to Create/Update

| Document | Action |
|----------|--------|
| `docs/MODEL_CONTRACT.md` | Update with any changes from implementation |
| `docs/DES_REFACTOR_REPORT.md` | **NEW**: Before/after KPI comparison from Phase 1 |
| `docs/CURRENT_ARCHITECTURE.md` | Update to reflect v3 state |
| `docs/UPGRADE_PLAN.md` | Mark completed phases |

### Final Validation Suite

| Test | Type | Phase |
|------|------|-------|
| Zero-noise consistency | Automated | 1 |
| Same-runway separation | Automated | 1 |
| Cross-runway separation | Automated | 1 |
| Reproducibility | Automated | 1 |
| Existing regression (3 instances) | Automated | 1 |
| Boundary state | Automated | 2 |
| Freeze integrity | Automated | 2 |
| Boundary constraint | Automated | 2 |
| Closed-loop completion | Automated | 3 |
| Closed-loop improvement | Automated | 3 |
| Dashboard rendering | Manual | 4 |
| Full 20-aircraft scenario | Manual + automated | 1-4 |

---

## 8. Implementation Dependencies

```
Phase 1 (Fix DES) ─────────→ Phase 2 (Rolling Horizon)
                                       │
                                       ├──→ Phase 3 (Closed Loop)
                                       │
                                       └──→ Phase 4 (Dashboard)
                                                    │
                                                    ▼
                                              Phase 5 (Docs)
```

Phase 1 is prerequisite for everything (separation semantics must be
correct before building on top).

Phase 2 is prerequisite for Phase 3 (boundary state concept needed for
closed-loop feedback).

Phase 4 can begin after Phase 2 (rolling horizon tab) and extend after
Phase 3 (closed-loop tab).

Phase 5 runs throughout but finalizes after Phase 4.

---

## 9. Reuse Map

| Existing component | Reuse in | Change needed |
|-------------------|----------|--------------|
| `milp_solver.solve_milp()` | Phase 2, 3 | Add `boundary` param |
| `milp_solver.verify_schedule()` | Phase 2 | Call on combined schedule |
| `policies.get_schedule()` | Phase 2 | Pass boundary to FCFS/CPS |
| `policies._feasible_time()` | Phase 2 | Accept initial_state |
| `statistics.paired_t_test()` | All phases | No change |
| `statistics.compute_fuel_savings()` | All phases | No change |
| `monte_carlo.run_all_policies()` | Phase 3 | Add closed-loop variant |
| `gantt.plotly_gantt_comparison()` | Phase 4 | Add window boundary overlay |
| `charts.plotly_sensitivity()` | Phase 4 | No change |
| `kpi_cards.show_*()` | Phase 4 | No change |

---

## 10. Risk and Mitigation

| Risk | Impact | Mitigation |
|------|--------|-----------|
| Phase 1 fix changes all KPI baselines | Reports need re-running | Document before/after in DES_REFACTOR_REPORT.md |
| Phase 3 closed-loop MC is slow (MILP per epoch per rep) | 100 reps x 10 epochs = 1000 solves | Cache MILP when flight set unchanged; reduce reps for testing |
| Boundary state makes MILP infeasible in some windows | Rolling horizon stalls | Fallback to FCFS (already implemented) |
| SimPy Resource conflicts with start-time separation | Architectural inconsistency | Keep Resource for physical exclusion; separation check uses `last_start` independently |

---

## 11. Open Assumptions

Carried forward from MODEL_CONTRACT.md. These must be resolved or
explicitly documented before the thesis defense:

1. **OA-1**: RECAT wake values are threshold-to-threshold
2. **OA-2**: Cross-runway values embed ROT allowance
3. **OA-3**: Freeze horizon = slide duration
4. **OA-5**: CPS uses heuristic, not MILP+constraint

See MODEL_CONTRACT.md Section 7 for full list.
