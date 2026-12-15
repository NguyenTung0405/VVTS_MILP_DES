# CURRENT ARCHITECTURE — VVTS MILP-DES v2

> Audit date: 27/06/2026
> Auditor: Independent code review + empirical testing
> Baseline commit: pre-v3 upgrade

---

## 1. Repository Map

```
vvts-milp-des/
├── config.py                          # [73 lines] All parameters, RECAT matrix, ROT, thresholds
├── requirements.txt                   # PuLP, SimPy, Streamlit, Plotly, Pandas, NumPy, SciPy
│
├── data/
│   ├── __init__.py
│   └── generate_synthetic.py          # [72 lines] Poisson arrivals, RECAT fleet mix, CSV I/O
│
├── models/
│   ├── __init__.py
│   ├── milp_solver.py                 # [223 lines] PuLP+CBC MILP formulation, verify_schedule()
│   ├── des_simulator.py               # [211 lines] SimPy DES engine, Monte Carlo wrapper
│   ├── policies.py                    # [167 lines] FCFS, CPS-k, MILP dispatcher
│   └── rolling_horizon.py            # [88 lines]  Sliding-window orchestrator (NOT used in dashboard)
│
├── analysis/
│   ├── __init__.py
│   ├── monte_carlo.py                 # [108 lines] MC orchestrator for all policies + sensitivity
│   └── statistics.py                  # [93 lines]  KPI computation, paired t-test, fuel/CO2
│
├── dashboard/
│   ├── __init__.py
│   ├── app.py                         # [344 lines] Streamlit 5-tab dashboard
│   ├── gantt.py                       # [~130 lines] Plotly Gantt charts (single + comparison)
│   ├── charts.py                      # [192 lines] Histogram, boxplot, sensitivity, delay bars
│   └── kpi_cards.py                   # [81 lines]  Metric cards for Streamlit
│
├── validation/
│   └── synthetic_test.py              # [120 lines] 3 hand-verified instances (5, 6, 8 aircraft)
│
└── docs/                              # Created by this audit
    ├── CURRENT_ARCHITECTURE.md        # This file
    ├── MODEL_CONTRACT.md              # Term definitions and separation semantics
    └── UPGRADE_PLAN.md                # Phased upgrade to v3
```

---

## 2. Module Responsibilities

### 2.1 `config.py` — Parameter Store

Single source of truth for all model parameters. No logic, only constants.

| Parameter group | Key values |
|----------------|-----------|
| RECAT_SAME_RWY | 6x6 matrix (seconds), A-F, range 80-180 |
| CROSS_RWY_SEP | ARR->DEP: 60s, DEP->ARR: 45s |
| ROT_MEAN / ROT_STD | Per RECAT category (A:60/9 ... F:45/5) |
| MILP | BIG_M=10000, MAX_DELAY=600, CBC_TIME_LIMIT=60, EARLY_LIMIT=30 |
| Rolling horizon | HORIZON_WINDOW=3600, HORIZON_SLIDE=900 |
| Monte Carlo | DEFAULT_MC_REPS=100, DEFAULT_NOISE_STD=90 |
| Fleet mix | D:75%, E:12%, C:8%, B:3%, F:2%, A:0% |

### 2.2 `models/milp_solver.py` — MILP Formulation

**Decision variables:**
- `t[i]`: scheduled start time (continuous, bounded)
- `d[i]`: delay (continuous, >= 0)
- `y[(i,j)]`: binary same-runway ordering
- `z[(i,j)]`: binary cross-runway ordering

**Objective:** `min sum(w_i * d_i)`

**Key constraints:**
- Same-runway: `t[j] >= t[i] + max(wake[ci,cj], ROT_mean[ci]) - M(1-y)` (start-to-start)
- Cross-runway: `t[j] >= t[i] + cross_sep - M(1-z)` (start-to-start)
- Time window: enforced via variable bounds
- CPS (optional): position constraint on same-runway ordering

**`verify_schedule()`**: Post-solve validation checking both same-runway
and cross-runway constraints on the combined schedule.

### 2.3 `models/des_simulator.py` — DES Engine

SimPy-based discrete-event simulation.

**Process flow per aircraft (`_aircraft_process`):**
1. Wait for noisy ETA (`earliest + noise`)
2. Enter queue
3. Wait for scheduled_time
4. Request runway (SimPy Resource, capacity=1)
5. Wait for same-runway separation (wake/ROT from `last_time`)
6. Wait for cross-runway separation (from other runway's `last_time`)
7. Occupy runway for stochastic ROT (lognormal)
8. Record actual_time and delay

**`RunwayState`** tracks: `last_time`, `last_recat`, `last_op`

**`run_monte_carlo()`**: N replications with per-seed noise maps.

### 2.4 `models/policies.py` — Three Scheduling Policies

- **FCFS**: Sort by target, greedy with `_feasible_time()` (wake + ROT + cross-rwy)
- **CPS-k**: Local search — pairwise swaps within ±k positions, max 200 iterations
- **MILP**: Thin wrapper around `milp_solver.solve_milp()`
- **`get_schedule()`**: Unified dispatcher

**`_feasible_time()`** logic:
```
t = max(target, last_same_rwy.time + max(wake, ROT), last_cross_rwy.time + cross_sep)
t = clamp(t, earliest, latest)
```
Uses `last.time` which is the **start time** of the previous aircraft (consistent with MILP).

### 2.5 `models/rolling_horizon.py` — Sliding Window

Slides a window across the dataset, solving MILP per window.

**Current logic (simplified):**
```python
while t_start <= t_max:
    window_df = aircraft with target in [t_start, t_end) AND not yet scheduled
    result = solve(window_df)      # NO boundary state passed
    commit all aircraft in result
    t_start += slide
```

### 2.6 `analysis/` — Statistics and Monte Carlo

- **`monte_carlo.py`**: Orchestrates MC for all policies and sensitivity sweeps
- **`statistics.py`**: KPI computation, paired t-test, fuel/CO2 savings, comparison tables

### 2.7 `dashboard/` — Streamlit UI

5 tabs: Data | Optimization | DES Validation | Comparison | Sensitivity.
All charts are Plotly. KPI cards use `st.metric()`.

---

## 3. Data Flow

```
┌──────────────────────┐
│ generate_synthetic.py │──→ DataFrame (id, recat, op, rwy, E, T, L, w)
│ or load_from_csv()   │
└──────────┬───────────┘
           │
     ┌─────▼──────┐
     │ policies.py │──→ get_schedule(df, policy)
     │  ├ FCFS     │        │
     │  ├ CPS-k    │        │
     │  └ MILP ────┤        │
     │    milp_    │        ▼
     │    solver.py│   Schedule DataFrame
     └────────────┘   (id, scheduled_time, delay)
           │                │
           │          ┌─────▼──────────┐
           │          │ des_simulator.py│──→ SimStats (delays, times, queue)
           │          │ run_monte_carlo │
           │          └─────┬──────────┘
           │                │
           │          ┌─────▼──────────┐
           │          │ statistics.py   │──→ KPI dict (mean, CI, p-value)
           │          │ monte_carlo.py  │
           │          └─────┬──────────┘
           │                │
     ┌─────▼────────────────▼──┐
     │      dashboard/app.py    │──→ Streamlit UI (5 tabs)
     │  gantt.py  charts.py    │
     │  kpi_cards.py           │
     └─────────────────────────┘
```

**Key observation:** `rolling_horizon.py` exists but is NOT called from
`dashboard/app.py`. The dashboard solves MILP on the full dataset in
one shot.

---

## 4. Current Test Results

```
Validation test run: 27/06/2026

Instance 1 (5ac basic):
  FCFS: 230.0s, MILP: 190.0s, improvement: +17.4%  — ALL PASS

Instance 2 (6ac wake diversity):
  FCFS: 310.0s, MILP: 310.0s, improvement: +0.0%   — ALL PASS

Instance 3 (8ac dense congestion):
  FCFS: 840.0s, MILP: 790.0s, improvement: +6.0%   — ALL PASS

Overall: 9/9 policy-instance combinations PASS (0 violations)
```

---

## 5. Bug Report — Empirically Verified

### BUG-1: DES same-runway separation from release time (CRITICAL)

**Location:** `des_simulator.py:97-98` and `des_simulator.py:76-78`

**Root cause:** `RunwayState.last_time` is set to `env.now + actual_rot`
(line 98), which is the **runway release time**. The separation check
(line 78) then computes:
```python
same_wait = max(0, st.last_time + max(wake, rot) - env.now)
```

This effectively requires: `a_j >= r_i + max(wake, ROT_mean)`,
i.e., release-to-start + separation. The correct requirement per
MODEL_CONTRACT is: `a_j >= a_i + max(wake, ROT_mean)` (start-to-start).

**Empirical proof:**
```
Test: Two D-D arrivals on 25R, scheduled at t=0 and t=80
MILP expects: gap = max(wake=80, ROT=50) = 80s → A2 at t=80
DES produces: A2 at t=132.7s (gap = 132.7s)
Discrepancy: +52.7s (≈ actual_rot of A1)
```

**Impact:** DES systematically inflates delays beyond MILP prediction.
All Monte Carlo KPIs are biased upward. MILP improvement percentage
appears smaller than the true value.

### BUG-2: DES cross-runway separation from release time (CRITICAL)

**Location:** `des_simulator.py:83-85` (same `cst.last_time` issue)

**Root cause:** Cross-runway separation uses `cst.last_time` which
includes `actual_rot` of the preceding aircraft on the other runway.

**Empirical proof:**
```
Test: ARR on 25R at t=0, DEP on 25L scheduled at t=60
MILP expects: gap = cross_sep(ARR→DEP) = 60s → DEP at t=60
DES produces: DEP at t=112.7s (gap = 112.7s)
Discrepancy: +52.7s (≈ actual_rot of ARR)
```

**Impact:** Same as BUG-1. Compounds with BUG-1 for aircraft affected by
both same-runway and cross-runway constraints.

### BUG-3: Rolling horizon — no boundary state between windows (HIGH)

**Location:** `rolling_horizon.py:53` — `get_schedule(window_df, policy)` called with no prior-window context.

**Root cause:** Each window's MILP solve is completely independent. No
information about the last scheduled aircraft (timing, RECAT, runway)
from the previous window is passed as constraints. The only coupling is
`all_scheduled_ids` which prevents re-scheduling but not constraint linking.

**Empirical proof (window=400s, slide=100s, 24 aircraft):**
```
Windows: 9
Combined schedule violations: 10
  - Wake/ROT violations at window boundaries: 2
    D3→D4 on 25L: gap=60s < required 80s
    A3→A4 on 25R: gap=60s < required 80s
  - Cross-runway violations: 8
    A3↔D4: gap=15s < required 60s
    A4↔D5: gap=55s < required 60s
    (and 6 more)
```

### BUG-4: No freeze / commit horizon (HIGH)

**Location:** `rolling_horizon.py` — no freeze mechanism.

**Description:** Aircraft are either "unscheduled" or "permanently
scheduled" (via `all_scheduled_ids`). There is no intermediate
"tentative" state where aircraft in the far portion of a window can be
re-optimized in the next window. This creates a greedy partitioning
scheme rather than a true rolling horizon.

### BUG-5: DES is open-loop only (MODERATE)

**Location:** `des_simulator.py:128-133` — all aircraft spawned at
initialization with fixed schedule.

**Description:** DES validates a pre-computed schedule but never feeds
actual execution state back to the MILP for re-optimization. The target
architecture requires closed-loop: DES executes one epoch → actual state
feeds next MILP solve.

### BUG-6: Combined schedule not globally validated (MODERATE)

**Location:** `rolling_horizon.py:80` — concatenation without
re-validation.

**Description:** The combined schedule from rolling horizon is assembled
by sorting `combined_rows` by `scheduled_time`, but `verify_schedule()`
is never called on the result. BUG-3 shows this can produce 10+
violations.

### BUG-7: Rolling horizon not integrated in dashboard (LOW)

**Location:** `dashboard/app.py` — `rolling_horizon` imported (line 19)
but never called.

**Description:** Tab 2 solves MILP on the full dataset in one shot. The
rolling horizon module is orphaned code.

---

## 6. Functionality Assessment

### Fully Implemented and Working

| Component | Location | Evidence |
|-----------|----------|---------|
| MILP formulation (segregated, RECAT, cross-rwy) | `milp_solver.py` | 9/9 tests PASS, Optimal status |
| FCFS greedy scheduler | `policies.py:47-84` | Correct start-to-start separation |
| CPS-k local search | `policies.py:107-146` | Works, position constraint verified |
| Data generation (Poisson, RECAT mix) | `generate_synthetic.py` | Matches spec fleet mix |
| Monte Carlo wrapper | `monte_carlo.py` | Same seed across policies (fair comparison) |
| Paired t-test | `statistics.py:22-42` | scipy.stats.ttest_rel, correct interpretation |
| Fuel/CO2 computation | `statistics.py:45-61` | 12 kg/min, 3.16 CO2/fuel ratio |
| Streamlit dashboard (5 tabs) | `dashboard/app.py` | All tabs functional |
| Gantt charts | `dashboard/gantt.py` | RECAT color coding, comparison subplots |
| Plotly charts (6 types) | `dashboard/charts.py` | Histogram, box, sensitivity, bars, improvement, MC distribution |
| Validation instances | `validation/synthetic_test.py` | 3 instances, all pass |

### Partially Implemented

| Component | Issue | Location |
|-----------|-------|----------|
| Rolling horizon | Works mechanically but has no boundary state (BUG-3, BUG-4) | `rolling_horizon.py` |
| DES engine | Works but has separation reference mismatch (BUG-1, BUG-2) | `des_simulator.py` |
| Schedule verification | `verify_schedule()` exists but not called after rolling horizon | `milp_solver.py:180` |

### Specified but Not Implemented

| Component | Spec reference |
|-----------|---------------|
| Freeze / commit horizon | Spec section 3 (implied) |
| Closed-loop MILP→DES→MILP feedback | Spec architecture diagram |
| DES event log (per-aircraft trace) | Spec section 6.3 |
| Boundary state passing between windows | Spec section 3 |
| Per-window KPI tracking in dashboard | Spec section 3 |
| Rolling horizon tab in dashboard | Not in spec but implied |
| Beasley OR-Library validation | Spec section 12, Tầng 1 |
| OpenSky ADS-B data fetch | Spec section 7.1 |

### Missing (Not in Spec Either)

| Component | Rationale for addition |
|-----------|----------------------|
| Zero-noise consistency test | Validates MILP-DES agreement |
| Cross-window violation test | Validates rolling horizon integrity |
| Reproducibility test | Validates seed management |

---

## 7. Architecture Diagrams

### 7.1 Current Architecture (v2)

```
                    ┌─────────────────────────────┐
                    │       INPUT DATA             │
                    │  generate_synthetic.py       │
                    │  or CSV upload               │
                    └──────────┬──────────────────┘
                               │
                    ┌──────────▼──────────────────┐
                    │   ONE-SHOT SCHEDULING        │
                    │                              │
                    │  ┌─────┐ ┌─────┐ ┌──────┐  │
                    │  │FCFS │ │CPS-3│ │ MILP │  │
                    │  └──┬──┘ └──┬──┘ └──┬───┘  │
                    │     │      │       │       │
                    │     └──────┼───────┘       │
                    │            │ schedules      │
                    └────────────┼────────────────┘
                                 │
                    ┌────────────▼────────────────┐
                    │   DES VALIDATION (open-loop) │
                    │   100 MC replications         │
                    │   noise on ETA only           │
                    │   NO feedback to scheduler    │
                    └────────────┬────────────────┘
                                 │
                    ┌────────────▼────────────────┐
                    │   KPI + STATISTICS           │
                    │   paired t-test              │
                    │   fuel / CO2 savings         │
                    └────────────┬────────────────┘
                                 │
                    ┌────────────▼────────────────┐
                    │   STREAMLIT DASHBOARD        │
                    │   5 tabs (Plotly)            │
                    └─────────────────────────────┘

    rolling_horizon.py exists but is NOT connected.
    DES has separation bugs (BUG-1, BUG-2).
```

### 7.2 Target Architecture (v3)

```
    ┌─────────────────────────────────────────────────────────┐
    │                  ROLLING HORIZON LOOP                    │
    │                                                          │
    │  ┌──────────┐    ┌──────────────┐    ┌──────────────┐  │
    │  │  INPUT   │───→│ MILP SOLVER  │───→│ DES ENGINE   │  │
    │  │  DATA    │    │ + boundary   │    │ (1 epoch)    │  │
    │  │          │    │   state      │    │              │  │
    │  └──────────┘    └──────┬───────┘    └──────┬───────┘  │
    │                         │                    │          │
    │                  ┌──────▼───────┐            │          │
    │                  │ FREEZE &     │            │          │
    │                  │ COMMIT       │◄───────────┘          │
    │                  │ + event log  │   actual state        │
    │                  └──────┬───────┘                       │
    │                         │                               │
    │                  boundary state                         │
    │                         │                               │
    │           t_epoch += slide ◄────────────────────────    │
    │                                                          │
    └──────────────────────────┬──────────────────────────────┘
                               │
                     ┌─────────▼──────────┐
                     │  MONTE CARLO        │
                     │  N replications of  │
                     │  full closed loop   │
                     └─────────┬──────────┘
                               │
                     ┌─────────▼──────────┐
                     │  KPI + STATISTICS   │
                     │  + event log agg.   │
                     └─────────┬──────────┘
                               │
                     ┌─────────▼──────────┐
                     │  STREAMLIT DASH     │
                     │  7 tabs (+ RH, CL)  │
                     └────────────────────┘
```
