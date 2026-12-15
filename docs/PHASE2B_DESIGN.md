# PHASE 2B — DESIGN: TRUE OPEN-LOOP ROLLING-HORIZON OPTIMIZATION

> Phase: 2B
> Date: 27/06/2026
> Prerequisite: Phase 1 (DES separation fix) + Phase 2A (state model)
> Scope: open-loop rolling-horizon optimization with boundary-aware
> scheduling, freeze/commit, and immutable EpochState snapshots.

---

## 1. Actual boundary vs committed scheduled boundary

Two distinct constraint sources are used in the rolling horizon, and they
must not be confused:

### 1.1 Actual runway boundary (`RunwayBoundary`)

Represents the **actual** state of a runway at the epoch start, from DES
execution or initial actual history provided by the caller. Contains:
- `last_actual_start` — the start-to-start separation reference for the
  next flight on this runway.
- `runway_release_time` — when the runway becomes physically free
  (descriptive only, NOT a separation reference).
- `last_recat`, `last_operation_type` — needed for wake and cross-runway
  separation.

**Constraint**: every flight `j` on runway `R` must satisfy
```
t_j >= last_actual_start + max(wake(last_recat, recat_j), ROT(last_recat))
```
Every flight `j` on the **other** runway with opposite operation must
satisfy cross-runway start-to-start separation from the boundary.

In open-loop Phase 2B, the actual boundary is **constant** across all
epochs (no DES feedback to update it). It is provided by the caller via
`initial_boundary`.

### 1.2 Committed scheduled boundary (`fixed_schedule`)

Represents flights that were **committed** (frozen) in previous epochs.
Their `scheduled_time` is locked and must not change. They participate in
separation constraints with flexible flights.

**Constraint**: for each committed flight `i`,
```
t_i == committed_scheduled_time  (fixed variable)
```
Committed flights participate in same-runway and cross-runway separation
with ALL other flights (fixed and flexible).

**Key distinction**: `last_actual_start` holds **actual** DES data, never
scheduled times. `fixed_schedule` holds **scheduled** times, never actual
data. The two are never mixed.

---

## 2. Fixed-variable formulation

The MILP includes ALL flights in the current epoch's solve (flexible +
committed). Each flight gets a time variable `t_i`:

- **Flexible flights**: `t_i` is free within `[earliest_i, latest_i]`.
- **Committed (fixed) flights**: `t_i == committed_scheduled_time` (hard
  equality constraint).

Separation constraints (same-runway wake/ROT and cross-runway) are added
between ALL pairs, regardless of fixed/flexible status. This ensures:
- Flexible flights respect separation from committed predecessors.
- Committed flights' separation with each other is verified (if violated,
  the MILP is infeasible, detecting bugs).

The objective minimises `sum(weight_i * d_i)` over all flights. Committed
flights contribute a constant offset (their delay is fixed).

---

## 3. Freeze/commit semantics

### 3.1 Freeze horizon

At epoch `k`, the freeze slice is `[t_k, t_k + freeze_horizon)`. After
solving, flights with `scheduled_time < freeze_end` are **committed**
(locked for all future epochs). Flights with `scheduled_time == freeze_end`
remain **PLANNED** (re-optimizable in the next epoch).

### 3.2 Commitment carry-over

Committed flights are carried forward in `committed_schedule` (a dict of
id → schedule record). In the next epoch, they become fixed variables in
the MILP and are included in the `fixed_schedule` parameter.

### 3.3 Rolling step policy

**NON-OVERLAP**: `rolling_step >= freeze_horizon` is required. This
guarantees the next epoch never starts before the previous freeze slice
ends, so no flight is simultaneously COMMITTED in epoch `k` and
re-considered as PLANNED in epoch `k+1`. A `rolling_step` smaller than
`freeze_horizon` would require a carry-over controller not implemented
here.

---

## 4. Epoch flow

```
for epoch k = 0, 1, 2, ...:
    1. Build schedule snapshot (committed records from previous epochs).
    2. Classify flights at current_time → partition + BoundaryState.
    3. Select flexible flights: not committed, not executed,
       target < lookahead_end.
    4. Build solver input: flexible + committed flights' input data.
       Build fixed_schedule: committed flights' schedule records.
    5. Solve policy (MILP/FCFS/CPS) with boundary + fixed_schedule.
    6. Verify solver output (against window, not full df).
    7. Freeze: commit flexible flights with scheduled_time < freeze_end.
    8. Build EpochState (immutable) with input/output records, partition,
       boundary, solver status, metadata.
    9. Validate: validate_epoch_state, validate_epoch_progression,
       validate_state_transition.
   10. Only if all validators clean → advance to next epoch.
   11. Advance: current_time += rolling_step.

After loop: build combined schedule from committed records.
Verify combined schedule with verify_rolling_schedule.
```

### 4.1 Open-loop state

- `executed_ids` is only from caller-provided `initial_executed` (terminal).
- No automatic EXECUTED transition from wall-clock or scheduled_time.
- Flights progress: UNSCHEDULED → COMMITTED (via solver + freeze).
- COMMITTED stays COMMITTED across epochs.
- DES execution and COMMITTED → EXECUTED belong to the closed-loop phase.

---

## 5. Failure and fallback behavior

### 5.1 Solver failure (no fallback)

If the primary policy returns `None` (infeasible) and no `fallback_policy`
is set, the controller returns a failure result with:
- `status = "FAILED (policy): ..."`
- `violations = [error_message]`
- partial schedule (committed so far)
- epoch log up to the failure point.

### 5.2 Fallback

If `fallback_policy` is set, the controller:
1. Tries the primary policy.
2. If it fails, tries the fallback (which must also be boundary-aware).
3. Logs both the primary failure and the fallback status in epoch metadata.
4. The fallback output goes through the same verification and validation.
5. `solver_status` in the epoch log shows "(fallback; primary ... failed)".

Fallback is **opt-in** (default is fail-fast).

---

## 6. Verifier (`verify_rolling_schedule`)

The Phase 2B verifier checks:

| Check | Description |
|-------|-------------|
| ID coverage | every input id appears exactly once in the schedule. |
| Duplicate IDs | no id appears more than once. |
| Time windows | `earliest <= scheduled_time <= latest` for each flight. |
| Same-runway separation | start-to-start `max(wake, ROT_prev)` for consecutive flights on each runway. |
| Cross-runway separation | start-to-start; **gap=0 IS a violation** when required separation > 0 (unlike Phase 1 `verify_schedule`). |
| Actual boundary | first flight on each runway satisfies separation from `RunwayBoundary.last_actual_start`. |
| Fixed committed times | committed flights' `scheduled_time` unchanged (freeze integrity). |

The verifier does NOT use `runway_release_time` as a separation reference.

---

## 7. Return value

```python
{
    "schedule": combined_dataframe,   # every input flight, sorted by time
    "objective": total_delay,
    "status": policy_name,            # or "FAILED (policy): error"
    "epochs": tuple[EpochState, ...], # immutable snapshots
    "epoch_log": DataFrame,           # per-epoch metadata
    "n_epochs": int,
    "violations": list[str],          # empty if valid
}
```

Each epoch log row contains: epoch index, start/end, freeze end, partition
counts, n_flexible, n_fixed, solver status, objective, solve time,
fallback flag, validation errors.

---

## 8. Boundary-aware FCFS and CPS

### FCFS

- Initial `last` state on each runway is set from `RunwayBoundary` (if
  non-empty).
- Committed (fixed) flights are placed at their committed time; flexible
  flights use `_feasible_time`.
- `last` state is updated after each flight.

### CPS

- Same initial state as FCFS.
- Committed flights are **not swapped** (their position is locked).
- Only flexible flights within ±k positions can be swapped.
- `_schedule_sequence` uses committed time for fixed flights.

### Empty boundary

When `boundary=None` and `fixed_schedule=None`, both FCFS and CPS behave
identically to Phase 1 (backward compatible).

---

## 9. Intentionally NOT implemented (deferred)

- DES per epoch (`run_epoch()`) — Phase 2C.
- Closed-loop MILP→DES→MILP feedback — Phase 2C.
- Automatic EXECUTED transition from simulation time — Phase 2C.
- Monte Carlo closed-loop — Phase 3.
- Dashboard rolling-horizon tab — Phase 4.
- Carry-over controller for `rolling_step < freeze_horizon` — future.
- IN_PROGRESS/STARTED state — Phase 2C.
