# MODEL CONTRACT — MILP-DES VVTS Runway Scheduling

> Version: 1.0 — 27/06/2026
> Status: Baseline definitions for v3 upgrade

This document defines the authoritative meaning of every time quantity,
state label, and separation rule used across MILP, DES, FCFS, CPS, and
rolling-horizon modules. All modules MUST use these definitions
consistently; any deviation is a bug.

---

## 1. Time Quantities

### 1.1 Input / Planning Times

| Symbol | Name | Definition | Set by |
|--------|------|-----------|--------|
| `E_i` | **earliest_time** | Earliest moment aircraft *i* may begin using its runway. `E_i = T_i - EARLY_LIMIT` (default 30 s). | Data generator / CSV input |
| `T_i` | **target_time** | Preferred / baseline time for aircraft *i* to begin its runway operation. For arrivals this approximates the ETA; for departures, the EOBT + taxi. | Data generator / CSV input |
| `L_i` | **latest_time** | Latest allowed time. `L_i = T_i + MAX_DELAY` (default 600 s). | Data generator / CSV input |

### 1.2 Schedule Times (MILP / FCFS / CPS output)

| Symbol | Name | Definition | Set by |
|--------|------|-----------|--------|
| `t_i` | **scheduled_start** | Time at which aircraft *i* is planned to begin using its assigned runway. This is the primary decision variable of the MILP. Constraint: `E_i <= t_i <= L_i`. | MILP solver / FCFS / CPS |
| `d_i` | **schedule_delay** | `d_i = max(0, t_i - T_i)`. The delay attributable to the scheduling decision itself, before any stochastic perturbation. | Derived from `t_i` and `T_i` |

### 1.3 Execution Times (DES output)

| Symbol | Name | Definition | Set by |
|--------|------|-----------|--------|
| `a_i` | **actual_start** | SimPy `env.now` at the instant aircraft *i* begins its runway operation (after acquiring the SimPy Resource and satisfying all separation waits). | DES engine |
| `r_i` | **actual_end** / **runway_release_time** | `r_i = a_i + actual_ROT_i`. The moment the runway becomes physically free. In SimPy, this is when the `with rwy.request()` block exits. | DES engine |
| `execution_delay` | **execution_delay** | `max(0, a_i - T_i)`. The total delay experienced under stochastic conditions. May differ from `d_i` because of noise, queuing, and stochastic ROT of predecessors. | DES engine |
| `waiting_time` | **waiting_time** | `a_i - t_i` if `a_i > t_i`, else 0. The additional wait beyond the schedule caused by real-time conditions (noise, ROT variability, queuing). | Derived |

### 1.4 Runway Occupancy Time

| Symbol | Name | Definition | Set by |
|--------|------|-----------|--------|
| `ROT_mean[c]` | **nominal_ROT** | Expected (mean) runway occupancy for an aircraft of RECAT category `c`. Used in MILP constraints as a deterministic lower bound. | `config.py` |
| `ROT_std[c]` | **ROT standard deviation** | Standard deviation per RECAT category, for stochastic sampling. | `config.py` |
| `actual_ROT_i` | **actual_ROT** | Stochastic sample from `Lognormal(ROT_mean[c_i], ROT_std[c_i])`. Duration aircraft *i* physically occupies the runway in DES. | DES engine (per replication) |

---

## 2. Separation Rules

### 2.1 Same-runway Wake Separation

**Constraint (MILP and greedy solvers):**

```
t_j >= t_i + max( S[c_i, c_j],  ROT_mean[c_i] )
```

where `S[c_i, c_j]` is the RECAT-EU time-based wake-vortex interval
from the 6x6 matrix `RECAT_SAME_RWY` in `config.py`, and *i* is the
leader, *j* the follower on the same runway.

**Interpretation:** The wake values in `RECAT_SAME_RWY` represent
**threshold-to-threshold** timing (converted from NM at 140 kts
approach speed). They start from the moment the leader crosses the
runway threshold, NOT from when the leader clears the runway. Therefore
separation is measured **start-to-start**.

Taking `max(wake, ROT_mean)` ensures that the follower does not begin
before the leader has nominally cleared, even when wake < ROT.

**DES enforcement:** The same `max(wake, ROT_mean)` gap must be measured
from the leader's **actual_start** (`a_i`), not from `runway_release_time`.

```
a_j >= a_i + max( S[c_i, c_j],  ROT_mean[c_i] )
```

Physical runway exclusion (no two aircraft simultaneously) is handled
separately by the SimPy Resource with capacity=1. The separation check
and the resource lock are independent mechanisms:
- Resource lock: prevents physical overlap.
- Separation check: ensures wake/ROT timing from start time.

### 2.2 Cross-runway Separation (Dependent Parallel)

**Constraint (MILP and greedy solvers):**

```
If ARR_i on 25R precedes DEP_j on 25L:
    t_j >= t_i + CROSS_RWY_SEP[("ARR","DEP")]     (= 60 s)

If DEP_j on 25L precedes ARR_i on 25R:
    t_i >= t_j + CROSS_RWY_SEP[("DEP","ARR")]     (= 45 s)
```

**Interpretation:** Cross-runway separation is measured
**start-to-start**, consistent with wake separation. The config values
(60 s, 45 s) are chosen to embed a conservative allowance for runway
occupancy; they are NOT additive with ROT.

**DES enforcement:** Cross-runway wait is computed from the other
runway's last **actual_start**, not from `runway_release_time`.

```
a_j >= a_i(other_rwy) + CROSS_RWY_SEP[(op_i, op_j)]
```

### 2.3 Summary: What is NOT Allowed

The following formulation is **incorrect** and constitutes the
double-counting bug:

```
WRONG: a_j >= r_i + max(wake, ROT)      (release + separation)
WRONG: a_j >= (a_i + actual_ROT_i) + cross_sep
```

These add ROT twice: once inside `r_i` and once inside `max(wake, ROT)`
or `cross_sep`.

---

## 3. Flight State Labels

| State | Definition | Who sets it |
|-------|-----------|-------------|
| **pending** | Aircraft known to the system but not yet scheduled by any optimizer window. It has input data (`E_i`, `T_i`, `L_i`, `c_i`, `o_i`) but no `t_i`. | Rolling-horizon orchestrator |
| **scheduled** | Aircraft has a `scheduled_start` (`t_i`) from an optimizer or greedy solver. The schedule may still be revised if the aircraft falls outside the freeze horizon. | MILP / FCFS / CPS |
| **committed** | Aircraft is inside the freeze horizon. Its `scheduled_start` is locked and will NOT be changed by subsequent optimizer windows. It becomes an input constraint (boundary state) for the next window. | Rolling-horizon orchestrator |
| **executed** | Aircraft has completed its runway operation in DES. It has `actual_start`, `actual_end`, `actual_ROT`, and `execution_delay`. This state is irreversible within a single simulation run. | DES engine |

State transitions:

```
pending → scheduled → committed → executed
                ↑            |
                └────────────┘
          (re-scheduled if outside freeze zone
           in a subsequent optimizer window)
```

---

## 4. Rolling-horizon Definitions

| Term | Definition |
|------|-----------|
| **rolling_epoch** | One iteration of the rolling-horizon loop. At each epoch, the optimizer solves for a lookahead window and commits a freeze slice. Duration = `HORIZON_SLIDE` (default 900 s = 15 min). |
| **lookahead_horizon** | The full time window submitted to the optimizer at each epoch. Duration = `HORIZON_WINDOW` (default 3600 s = 60 min). Range: `[t_epoch, t_epoch + HORIZON_WINDOW)`. |
| **freeze_horizon** | The front portion of the lookahead window whose decisions are committed (locked) after solving. Duration = `HORIZON_SLIDE` (default 900 s = 15 min). Range: `[t_epoch, t_epoch + HORIZON_SLIDE)`. Aircraft scheduled in this zone become *committed*; those outside remain *scheduled* and may be re-optimized in the next epoch. |
| **boundary_state** | The timing and RECAT information of the last committed aircraft on each runway, passed forward as initial constraints for the next epoch's MILP solve. Contains: `last_arr_start`, `last_arr_recat`, `last_dep_start`, `last_dep_recat`. |

**Illustration:**

```
Epoch k:
  Lookahead: [t_k ......................... t_k + 3600)
  Freeze:    [t_k ... t_k + 900)
                   ↑ committed         ↑ tentative (re-optimizable)

Epoch k+1:
  t_{k+1} = t_k + 900
  Lookahead: [t_{k+1} ......................... t_{k+1} + 3600)
  Boundary state: last committed ARR & DEP from epoch k
  Committed flights from epoch k: fixed constraints (not variables)
```

---

## 5. KPI Definitions

| KPI | Formula | Scope |
|-----|---------|-------|
| Total delay | `sum(d_i)` (deterministic) or `sum(execution_delay_i)` (DES) | Per window or full schedule |
| Mean delay | `total_delay / N` | Per window or full schedule |
| P95 delay | `percentile(delays, 95)` | Per replication |
| Max delay | `max(delays)` | Per replication |
| Throughput | `N / T_window * 3600` (aircraft/hour) | Per window |
| Max queue | `max(queue_length(t))` over simulation time | Per replication |
| Fuel wasted | `total_delay_s / 60 * 12.0` (kg) | Per window |
| CO2 emitted | `fuel_kg * 3.16` (kg) | Per window |
| Improvement | `(1 - delay_policy / delay_FCFS) * 100` (%) | Comparison metric |

---

## 6. Data Layer Separation

The system maintains four distinct data layers that must never be mixed:

1. **Input data**: Aircraft properties (`id`, `recat`, `operation`,
   `runway`, `earliest`, `target`, `latest`, `weight`). Immutable after
   generation.

2. **Schedule data**: Optimizer output (`scheduled_start`, `delay`).
   One schedule per policy per window. Never overwritten by DES results.

3. **Event log**: DES execution trace. One log per replication. Contains
   `flight_id`, `operation`, `runway`, `scheduled_start`,
   `actual_start`, `actual_end`, `target_time`, `actual_rot`,
   `waiting_time`, `schedule_delay`, `execution_delay`,
   `wait_cause`.

4. **KPI output**: Aggregated statistics across replications. Derived
   from event logs, never from raw schedule data.

---

## 7. Open Assumptions

Items where the spec is silent or ambiguous. Each must be resolved
before the corresponding code change, or documented as an explicit
modeling choice in the thesis.

| # | Assumption | Current choice | Impact |
|---|-----------|---------------|--------|
| OA-1 | RECAT wake values represent threshold-to-threshold timing (includes leader occupancy implicitly) | Yes — separation measured start-to-start | If actually clear-to-threshold, MILP constraints need `t_j >= t_i + ROT_i + wake` instead |
| OA-2 | Cross-runway separation values (60/45 s) embed a conservative ROT allowance | Yes — not additive with ROT | If operational intent is "clear + 60 s", formulation changes significantly |
| OA-3 | Freeze horizon = slide duration (15 min) | Yes — simplest model | Could be a fraction of slide; spec does not define |
| OA-4 | Re-optimization of non-frozen aircraft uses original `target_time`, not revised estimates | Yes | In closed-loop, DES feedback could update targets |
| OA-5 | CPS-3 is implemented as local-search heuristic (Dear 1976), not as MILP with CPS constraint | Yes — matches literature | Spec shows CPS as MILP constraint; code uses heuristic. Both are valid approaches |
| OA-6 | Monte Carlo noise applies only to ETA, not to scheduled_time or wake separations | Yes | Spec section 6.5 says "ETA, ROT"; current code applies noise to ETA and stochastic ROT |
| OA-7 | Delay is measured from `target_time` to `actual_start`, not to operation completion | Yes | Alternative: delay until gate arrival (not modeled) |
