# PHASE 1 CLOSURE REPORT

> Scope: Close the two mandatory conditions from `docs/PHASE1_ACCEPTANCE_REVIEW.md`
> (PASS WITH CONDITIONS) so Phase 1 may be declared done and Phase 2 (rolling
> horizon) may start.
> Date: 27/06/2026
> Operator: opencode build session

---

## 1. Files changed

| File | Change |
|------|--------|
| `validation/test_des_consistency.py` | Rewrote **Test B** to cover the ROT-dominated regime, added mutation-injection sub-tests, added a stochastic-ROT sub-test for the `wait_cause == "rot"` label, generalized `_run_deterministic` to accept `deterministic_rot`/`seed`. No production logic touched. |

**No changes** to `models/des_simulator.py`, `models/milp_solver.py`,
`models/policies.py`, `models/rolling_horizon.py`, `config.py`,
`docs/MODEL_CONTRACT.md`, `dashboard/app.py`, or any other file. The
production separation logic (`des_simulator.py:101` — `same_wait = max(0,
st.last_start + max(wake, rot_prev) - env.now)`) is confirmed correct and
left untouched. The naming `actual_end ≡ runway_release_time` per
`MODEL_CONTRACT.md` is preserved.

---

## 2. How the `ROT > wake` scenario was constructed

The production `config.py` can never satisfy `ROT > wake` for any RECAT
pair: `RECAT_SAME_RWY` minimum is 80 s (`("D","D")` and below) while
`ROT_MEAN` maximum is 60 s (category A). The scenario therefore must be
created artificially inside the test scope only.

Method (scoped monkeypatch with `try/finally`):

1. Save `cfg.ROT_MEAN["D"]` (= 50) into `saved_rot_d`.
2. Inside a `try:` block, set `cfg.ROT_MEAN["D"] = 100`.
   - `wake(D→D) = cfg.RECAT_SAME_RWY[("D","D")] = 80` (un-touched).
   - `rot_prev = cfg.ROT_MEAN["D"] = 100 > wake = 80`  → ROT dominates,
     `max(wake, rot_prev) = 100`.
3. Build two same-runway D arrivals `L1` (leader) and `F1` (follower) on
   `25R`, with a **tight hand-made schedule** (`scheduled_time` 0 and 80).
   The follower is scheduled exactly at the wake gap (80 s), which is
   strictly less than `rot_prev` (100 s), so the ROT separation has to
   push it later.
4. Run the DES with **zero noise** (every `noise_map[id] = 0.0`).
5. In `finally:`, restore `cfg.ROT_MEAN["D"] = saved_rot_d` **and**
   restore `des_mod._aircraft_process` (mutated only during the
   mutation sub-tests). The restore runs even if an assertion raised,
   so the global module state is always left clean.

The patch only changes `ROT_MEAN["D"]` for the duration of Case 2; all
other RECAT categories and every other module constant are untouched, so
the wake-dominated Case 1 and Tests A, C-F still observe the production
config.

---

## 3. Observed wake / ROT / actual-start gap values

### 3.1 Case 1 — wake-dominated (production config)

| Quantity | Value (s) |
|----------|-----------|
| `wake(D→D)` | 80 |
| `ROT_mean(D)` | 50 |
| `expected gap = max(wake, ROT)` | 80 |
| **measured gap** | **80.0** |
| anti-sum: `wake + ROT` | 130 |
| `wait_cause` (follower) | `queue` (resource holds via ROT=50; same_wait=0; start> sched → label "queue") |

### 3.2 Case 2 — ROT-dominated (monkeypatched)

Correct production code, `deterministic_rot=True`:

| Quantity | Value (s) |
|----------|-----------|
| `wake(D→D)` | 80 |
| `ROT_prev` (= `ROT_MEAN["D"]`, patched) | 100 |
| `expected gap = max(wake, ROT_prev)` | 100 |
| **measured gap** | **100.0** |
| `wait_cause` (follower) | `queue` (see §6 finding) |

Gap contract checks (all PASS):

```
gap == ROT_prev         : PASS   (100 == 100)
gap == max(wake, ROT)   : PASS   (100 == 100)
gap != wake             : PASS   (100 !=  80)
gap != wake + ROT       : PASS   (100 != 180)
```

### 3.3 Mutation A — wake-only bug (DES ignores ROT_prev)

`same_wait = max(0, last_start + wake - env.now)` instead of
`... + max(wake, rot_prev) ...`. Run with `deterministic_rot=False`,
`seed=30`, zero noise (so the leader's sampled `actual_rot ≈ 92.54 <
rot_prev=100`, decoupling resource from separation):

| Quantity | Value (s) |
|----------|-----------|
| leader `actual_rot` (sampled) | 92.54 |
| correct gap (same seed) | 100.0 |
| **buggy gap** | **92.54** |
| follower `wait_cause` | `queue` |
| Detection criterion (`gap < ROT_prev - 1`) | PASS |

The wake-only bug is **detected**: the follower is allowed to start at the
leader's release time (92.54) instead of waiting for the ROT separation
(100), collapsing the gap below `rot_prev`.

### 3.4 Mutation B — release-time separation bug (old Phase-1 bug)

`same_wait = max(0, last_start + max(wake, rot_prev) + rot_prev - env.now)`
(reproduces the original release-time reference `actual_start +
actual_rot`). Same seed=30 stochastic run:

| Quantity | Value (s) |
|----------|-----------|
| correct gap | 100.0 |
| **buggy gap** | **200.0** (≈ `rot_prev + rot_prev`) |
| Detection criterion (`gap > ROT_prev + 50`) | PASS |

The release+separation bug is **detected**: the gap is inflated by an extra
`rot_prev` (the leader's ROT double-counted into the separation).

### 3.5 Case 2b — genuine `wait_cause == "rot"` (stochastic ROT)

A code-path liveness check: scan `seed ∈ [0, 200)` with
`deterministic_rot=False`, zero noise, `ROT_MEAN["D"]=100`, looking for a
realization where the follower's `wait_cause == "rot"` **and** the gap
still equals `rot_prev` (i.e. a real ROT-separation wait, not an
artifact). Found at:

| Quantity | Value |
|----------|-------|
| `seed` | 30 |
| leader `actual_rot` (sampled) | 92.54 s |
| `ROT_prev` (mean, drives separation) | 100 s |
| wake | 80 s |
| **measured gap** | **100.0 s** |
| follower `wait_cause` | **`rot`** |
| Result | PASS |

So the `wait_cause = "rot"` branch in `des_simulator.py:104` is reachable
and observed with the right semantics.

---

## 4. `wait_cause` results

| Test point | `wait_cause` (follower) | Interpretation |
|------------|------------------------|----------------|
| Case 1 (wake-dominated, deterministic) | `queue` | resource + wake branch path; same_wait=0 (wake already met) → start>sched → "queue". |
| Case 2 (ROT-dominated, deterministic) | `queue` | leader holds resource exactly until ROT separation expires; same_wait=0 → "queue" (see §6). |
| Case 2b (ROT-dominated, stochastic, seed=30) | **`rot`** | leader vacates at 92.54 < 100; same_wait=100−92.54>0; `wake(80) < rot_prev(100)` → branch `else "rot"`. |
| Mutation A (wake-only, stochastic, seed=30) | `queue` | same_wait=0 (wake already met) → "queue" (the bug shrinks the gap below `rot_prev`, detected). |

The `rot` label fires exactly in the regime where the ROT separation
genuinely adds waiting time after the runway becomes free; this is the
production Monte-Carlo path (`deterministic_rot=False`), confirming the
ROT branch is live and not dead code.

---

## 5. Full test results

### 5.1 `python validation/synthetic_test.py` — 9/9 PASS

```
Instance 1 (5ac basic):   FCFS PASS  CPS PASS  MILP PASS
Instance 2 (6ac wake):    FCFS PASS  CPS PASS  MILP PASS
Instance 3 (8ac dense):   FCFS PASS  CPS PASS  MILP PASS
Overall: ALL PASS
```

### 5.2 `python validation/test_des_consistency.py` — 6/6 PASS

```
Test A: PASS   (zero-noise consistency, 3 inst × 2 pol, max|actual-sched| = 0.00s)
Test B: PASS
    Case 1 (wake>ROT, D-D):            gap=80.0  == max(wake,ROT)        PASS
      anti-sum: gap != wake+ROT (130)                           PASS
    Case 2 (ROT>wake, D-D, correct):  gap=100.0 == ROT_prev       PASS
      gap==ROT_prev:                  PASS
      gap==max(wake,ROT):              PASS
      gap!=wake:                       PASS
      gap!=wake+ROT:                   PASS
      Mutation A (wake-only):   gap=92.54  (< 100)  PASS  [detected]
      Mutation B (release+sep): gap=200.0  (> 150)  PASS  [detected]
      wait_cause=='rot' reachable (seed=30): PASS  (leader actual_rot=92.54, gap=100, cause=rot)
      Config reverted (ROT_MEAN['D']=50):     PASS
      _aircraft_process restored:             PASS
Test C: PASS   (cross-runway ARR/DEP MILP-DES gap match, both directions)
Test D: PASS   (reproducibility: identical delays, KPIs, events)
Test E: PASS   (3 instances × 3 policies, 0 violations)
Test F: PASS   (event-log completeness: 12 fields × 3 reps × 8 aircraft)
Overall: 6/6 passed
```

### 5.3 Combined

- **9/9** regression checks (`synthetic_test.py`) PASS — no regression.
- **6/6** Phase 1 groups (`test_des_consistency.py`) PASS.
- Test B now exercises **both** the wake-dominated branch (Case 1,
  production config) **and** the ROT-dominated branch (Case 2,
  monkeypatched), and additionally proves via **mutation injection**
  that the suite detects the two classic bugs (wake-only, release+sep).
- Zero-noise consistency (Test A) is unchanged: `max|actual − sched| =
  0.00 s` across 3 instances × 2 policies.

---

## 6. Dashboard smoke test

Command:

```
streamlit run dashboard/app.py --server.headless true --server.port 8765 --browser.gatherUsageStats false
```

Results (process started in background, probed, then killed):

| Probe | Result |
|-------|--------|
| `GET /_stcore/health` | **HTTP 200**, body = `ok` |
| `GET /` (main page) | **HTTP 200**, body length = 1522 bytes |
| Process disposition | **killed** (PID terminated after probing) |

Dashboard imports and renders without error, satisfying Mandatory
Condition 2 of the acceptance review.

---

## 7. Configuration restoration confirmation

`ROT_MEAN["D"]` is restored inside the `finally:` block of Case 2, and
verified at the end of Test B:

```
Config reverted (ROT_MEAN['D']=50): [PASS]
_aircraft_process restored:        [PASS]
```

Config and module state are therefore left byte-identical to the
production values for any subsequent test in the same process. No long-term
modification to `config.py` was made (the file itself was never edited).

---

## 8. Confirmation: no Phase 2 content implemented

This round implemented **only** the Phase 1 closure work:

- Fix Test B (the ROT>wake test condition).
- Add mutation-injection sub-tests proving Test B detects both the
  wake-only bug and the release+separation bug.
- Add a `wait_cause == "rot"` liveness check (stochastic ROT, zero noise).
- Run the full test suite + dashboard smoke test.
- Write this closure report.

The following Phase 2 items were **not** touched and remain for the next
phase (per `UPGRADE_PLAN.md`):

- `models/rolling_horizon.py` — unchanged, NOT exercised here.
- BUG-3 (no boundary state), BUG-4 (no freeze/commit horizon),
  BUG-6 (combined schedule not validated), BUG-7 (rolling horizon not in
  dashboard).
- No rolling-horizon logic, no freeze/commit, no horizon window, no
  dashboard integration of rolling horizon.

The naming `actual_end ≡ runway_release_time` (per `MODEL_CONTRACT.md`)
is preserved; no rename was performed.

---

## 9. Residual findings and notes

1. **`wait_cause == "rot"` is unreachable under `deterministic_rot=True`
   in a same-runway 2-aircraft pair.** When ROT is deterministic, the
   leader's `actual_rot = ROT_MEAN[leader_recat] = rot_prev` (the same
   `cfg.ROT_MEAN` key drives *both* the occupancy and the
   separation-lookup `rot_prev`). The leader therefore vacates the
   runway at exactly `rot_prev` after its start, so
   `same_wait = max(0, last_start + max(wake, rot_prev) - env.now) = 0`
   whenever `wake <= rot_prev`. The follower's `wait_cause` stays `"none"`
   and is re-labelled `"queue"` by `des_simulator.py:146-147` (because
   `actual_start > sched_time + 0.1`).
   The ROT **separation logic** is still exercised correctly (the `max`
   is applied); only the *positive-wait label* is silent. This is a
   design property of the current implementation, not a bug.
   The closure test therefore verifies the label via the
   `deterministic_rot=False` path (Case 2b), where `actual_rot` is
   sampled below the mean and the leader vacates early, so a genuine
   positive `same_wait` with ROT dominating is observed — `wait_cause ==
   "rot"` at `seed=30`.

2. **Test B Case 2's deterministic gap is `100` but its `wait_cause` is
   `"queue"`, not `"rot"`.** This is consistent with finding (1): under
   deterministic ROT the ROT branch yields a 0-wait (resource masks it)
   yet the *gap* still equals `max(wake, rot_prev) = 100`. The contract
   we actually need to defend (gap == max(wake, ROT_prev), never
   wake-only, never wake+ROT) is fully verified. The label `"rot"` is
   additionally verified in Case 2b.

3. **No regression elsewhere.** Tests A, C, D, E, F pass unchanged; the
   production config is not modified; the dashboard still health-checks
   `ok` and returns HTTP 200.

4. **Tolerance is 0.5 s.** All deterministic scenarios produce
   **exact** agreement (0.00 s for Test A; 80.0 / 100.0 / 200.0 for Test
   B Cases 1/2/2b). The 0.5 s tolerance is unchanged from the original
   suite (the acceptance review's optional recommendation to tighten it
   was not in scope here).

---

## 10. Conclusion

Both mandatory conditions of the independent Phase 1 acceptance review
are now satisfied:

1. **ROT > wake test case added** (`test_des_consistency.py` Test B
   Case 2 + 2b), with mutation injection proving detection of both the
   wake-only and the release+separation bugs.
2. **Dashboard runtime verified** — `/_stcore/health` returns `ok`, main
   page returns HTTP 200.

All 15 of the pre-existing acceptance checks continue to pass (9/9 in
`synthetic_test.py`, 6/6 in `test_des_consistency.py`) and the new ROT
branch coverage lifts the suite's bug-detection power as recommended by
finding W-1.

---

## PHASE 1 CLOSURE COMPLETE

All mandatory conditions are met, no regression introduced, production
logic and contracts are untouched, and no Phase 2 (rolling horizon)
content has been implemented in this round. The repository is ready for
Phase 2 to begin in a separate, dedicated work session.