"""Chapter 3 v3 DES (muc 3.6) — executes a planned schedule under noise.

Resources
  25R: dedicated capacity-1 resource for arrivals (landing occupancy).
  25L: ONE physical capacity-1 resource shared by departure take-offs
       [t_j, t_j + ROT_j] and arrival crossings [c_i, c_i + tau_cross].
       The capacity-1 resource makes overlapping 25L occupancy impossible
       by construction; crossings queue FIFO (SimPy request order).

The DES never re-optimises: events are only postponed until resources and
separations are safe. An arrival may not begin crossing earlier than its
planned crossing_time; the actual crossing request time is
    max(c_i_plan, t_i_actual + ROT_i_actual + delta)      (3.14)

Separation waits happen BEFORE the runway resource is requested; after
acquiring, a final re-check covers state changes that occurred while
queued. Thus a runway is held (almost) only during physical occupancy —
a departure no longer "reserves" 25L while waiting for wake separation,
which would artificially inflate crossing_wait_actual.

Noise (muc 3.6.2): non-negative ETA deviation and non-negative ROT
increase over the RECAT base value. tau_cross stays fixed at 45 s.
Actual ROT > 60 s is flagged (rot_exceeds_60) and reported separately.
The same seed produces the same noise maps for FCFS and MILP because the
maps are keyed by flight id from the input df, independent of schedule.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import simpy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from chapter3.params import Chapter3Params, rot, same_rwy_sep

ROT_LIMIT_AIP = 60.0   # AIP VVTS vacate-within-60s reference limit


@dataclass
class DesRecord:
    flight_id: str
    operation: str
    recat: str
    planned_start: float
    actual_start: float = np.nan
    actual_rot: float = np.nan
    target: float = np.nan
    execution_delay: float = np.nan       # max(0, actual_start - target)
    planned_crossing: float = np.nan      # ARR only
    actual_crossing: float = np.nan       # ARR only
    crossing_wait_actual: float = np.nan  # ARR only
    rot_exceeds_60: bool = False


@dataclass
class _LastOp:
    start: float = -1e9
    recat: str | None = None


@dataclass
class DesResult:
    records: list[DesRecord] = field(default_factory=list)
    occupancy_25L: list[tuple[float, float, str]] = field(default_factory=list)
    occupancy_25R: list[tuple[float, float, str]] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.__dict__ for r in self.records])

    def overlap_violations_25L(self, tol: float = 1e-6) -> list[str]:
        """Independent post-check: no two 25L occupancy intervals overlap."""
        out = []
        ivs = sorted(self.occupancy_25L)
        for a in range(len(ivs)):
            for b in range(a + 1, len(ivs)):
                s1, e1, id1 = ivs[a]
                s2, e2, id2 = ivs[b]
                if s1 < e2 - tol and s2 < e1 - tol:
                    out.append(f"25L overlap: {id1} [{s1:.1f},{e1:.1f}] vs "
                               f"{id2} [{s2:.1f},{e2:.1f}]")
        return out


def make_noise_maps(df: pd.DataFrame, seed: int,
                    eta_sigma: float = cfg.DEFAULT_NOISE_STD,
                    rot_noise: bool = True) -> tuple[dict, dict]:
    """Half-normal, non-negative noise keyed by flight id.

    Returns (eta_noise, rot_delta). Deterministic in (df ids, seed) so the
    exact same draws are reused for FCFS and MILP.
    """
    rng = np.random.default_rng(seed)
    ids = list(df["id"])
    recat = dict(zip(df["id"], df["recat"]))
    eta = {i: float(abs(rng.normal(0.0, eta_sigma))) for i in ids}
    rd = {}
    for i in ids:
        sd = float(cfg.ROT_STD.get(recat[i], 6))
        rd[i] = float(abs(rng.normal(0.0, sd))) if rot_noise else 0.0
    return eta, rd


def _wait_for(env: simpy.Environment, ready_fn):
    """Re-check loop: wait until ready_fn() <= now (state may move while
    waiting, e.g. a landing occurs during a departure's separation wait)."""
    while True:
        ready = ready_fn()
        if env.now >= ready - 1e-9:
            return
        yield env.timeout(ready - env.now)


def run_des_ch3(schedule: pd.DataFrame,
                params: Chapter3Params | None = None,
                eta_noise: dict[str, float] | None = None,
                rot_delta: dict[str, float] | None = None) -> DesResult:
    """Execute one planned schedule (FCFS or MILP output) once.

    schedule must contain: id, recat, operation, target, scheduled_time,
    and crossing_time for ARR when the crossing extension is enabled.
    Zero noise reproduces the plan exactly (feasible plans wait nowhere).
    """
    p = params or Chapter3Params()
    eta_noise = eta_noise or {}
    rot_delta = rot_delta or {}

    env = simpy.Environment()
    rwy_25R = simpy.Resource(env, capacity=1)
    rwy_25L = simpy.Resource(env, capacity=1)

    last_landing = _LastOp()     # last landing start on 25R (R3-ARR, R4 for DEP)
    last_takeoff = _LastOp()     # last take-off start on 25L (R3-DEP, R4 for ARR)

    result = DesResult()

    def arr_process(ac: dict, rec: DesRecord):
        noise = float(eta_noise.get(ac["id"], 0.0))
        ready = max(float(ac["scheduled_time"]), float(ac["target"]) + noise)
        if env.now < ready:
            yield env.timeout(ready - env.now)

        # R3 vs previous landing, R4 vs last take-off start (DEP->ARR 45s).
        def sep_ready():
            r = last_landing.start + (
                same_rwy_sep(last_landing.recat, ac["recat"])
                if last_landing.recat else 0.0)
            r = max(r, last_takeoff.start + p.sep_da)
            return r

        # Wait for the expected separation BEFORE requesting the runway so
        # 25R is not reserved while the aircraft cannot yet use it.
        yield from _wait_for(env, sep_ready)

        with rwy_25R.request() as req:
            yield req
            # Final re-check: state may have moved while queued.
            yield from _wait_for(env, sep_ready)

            t_land = env.now
            actual_rot = rot(ac["recat"]) + float(rot_delta.get(ac["id"], 0.0))
            last_landing.start = t_land
            last_landing.recat = ac["recat"]
            rec.actual_start = t_land
            rec.actual_rot = actual_rot
            rec.execution_delay = max(0.0, t_land - float(ac["target"]))
            rec.rot_exceeds_60 = actual_rot > ROT_LIMIT_AIP
            result.occupancy_25R.append((t_land, t_land + actual_rot, ac["id"]))
            yield env.timeout(actual_rot)

        if not p.enable_crossing:
            return

        # Taxi delta to the 25L stop bar.
        yield env.timeout(p.delta)
        stopbar = env.now   # = t_land + actual_rot + delta

        # (3.14): never cross earlier than planned crossing_time.
        c_plan = float(ac.get("crossing_time", np.nan))
        cross_ready = stopbar if np.isnan(c_plan) else max(c_plan, stopbar)
        if env.now < cross_ready:
            yield env.timeout(cross_ready - env.now)

        with rwy_25L.request() as req:   # FIFO queue with take-offs/crossings
            yield req
            c_actual = env.now
            rec.planned_crossing = c_plan
            rec.actual_crossing = c_actual
            rec.crossing_wait_actual = max(0.0, c_actual - stopbar)
            result.occupancy_25L.append(
                (c_actual, c_actual + p.tau_cross, ac["id"] + ":cross"))
            yield env.timeout(p.tau_cross)

    def dep_process(ac: dict, rec: DesRecord):
        noise = float(eta_noise.get(ac["id"], 0.0))
        ready = max(float(ac["scheduled_time"]), float(ac["target"]) + noise)
        if env.now < ready:
            yield env.timeout(ready - env.now)

        # R3 vs previous take-off, R4 vs last landing start (ARR->DEP 60s).
        def sep_ready():
            r = last_takeoff.start + (
                same_rwy_sep(last_takeoff.recat, ac["recat"])
                if last_takeoff.recat else 0.0)
            r = max(r, last_landing.start + p.sep_ad)
            return r

        # Wait for the expected separation BEFORE requesting 25L: the
        # runway must not be reserved while the departure cannot roll yet,
        # otherwise crossings queue behind an idle hold and
        # crossing_wait_actual is inflated artificially.
        yield from _wait_for(env, sep_ready)

        with rwy_25L.request() as req:
            yield req
            # Final re-check after acquiring (a landing may have occurred
            # while queued); only this residual wait still holds 25L, so
            # occupancy beyond [t_off, t_off + ROT] is minimal.
            yield from _wait_for(env, sep_ready)

            t_off = env.now
            actual_rot = rot(ac["recat"]) + float(rot_delta.get(ac["id"], 0.0))
            last_takeoff.start = t_off
            last_takeoff.recat = ac["recat"]
            rec.actual_start = t_off
            rec.actual_rot = actual_rot
            rec.execution_delay = max(0.0, t_off - float(ac["target"]))
            rec.rot_exceeds_60 = actual_rot > ROT_LIMIT_AIP
            result.occupancy_25L.append((t_off, t_off + actual_rot, ac["id"]))
            yield env.timeout(actual_rot)

    for _, row in schedule.sort_values("scheduled_time").iterrows():
        ac = row.to_dict()
        rec = DesRecord(
            flight_id=str(ac["id"]), operation=str(ac["operation"]),
            recat=str(ac["recat"]),
            planned_start=float(ac["scheduled_time"]),
            target=float(ac["target"]),
        )
        result.records.append(rec)
        proc = arr_process if ac["operation"] == "ARR" else dep_process
        env.process(proc(ac, rec))

    env.run()
    return result
