"""
SimPy discrete-event simulation for VVTS runway operations.
Validates MILP / FCFS / CPS schedules under stochastic noise.

v3 fix: separation measured from actual_start (start-to-start),
not from runway_release_time. See docs/MODEL_CONTRACT.md.
"""

from __future__ import annotations
import sys
from pathlib import Path
from dataclasses import dataclass, field

import simpy
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


@dataclass
class RunwayState:
    last_start: float = -9999.0
    last_recat: str = "D"
    last_op: str = "ARR"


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
    waiting_time: float
    schedule_delay: float
    execution_delay: float
    wait_cause: str
    disturbance_delay: float = 0.0
    rot_delta: float = 0.0


@dataclass
class SimStats:
    delays: list = field(default_factory=list)
    times: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    queue_log: list = field(default_factory=list)
    events: list = field(default_factory=list)
    _queue_len: int = 0

    def enter_queue(self, t: float):
        self._queue_len += 1
        self.queue_log.append((t, self._queue_len))

    def leave_queue(self, t: float):
        self._queue_len -= 1
        self.queue_log.append((t, self._queue_len))

    def record(self, ac_id: str, actual_time: float, delay: float):
        self.ids.append(ac_id)
        self.times.append(actual_time)
        self.delays.append(delay)


@dataclass
class EpochResult:
    """DES execution slice used by the Phase 2C closed-loop controller."""
    flight_events: list[FlightEvent] = field(default_factory=list)
    executed_flights: list[str] = field(default_factory=list)
    last_flight_25R: str | None = None
    last_flight_25L: str | None = None
    runway_available_25R: float | None = None
    runway_available_25L: float | None = None
    actual_start: dict[str, float] = field(default_factory=dict)
    actual_end: dict[str, float] = field(default_factory=dict)
    sim_time: float = 0.0
    disturbance_applied: bool = False
    disturbed_flight_ids: list[str] = field(default_factory=list)
    planned_vs_actual: dict[str, tuple[float, float]] = field(default_factory=dict)


def _boundary_to_runway_state(boundary, runway: str) -> RunwayState:
    if boundary is None:
        return RunwayState()
    rb = boundary.runway_boundary(runway)
    if rb is None or rb.is_empty():
        return RunwayState()
    return RunwayState(
        last_start=float(rb.last_actual_start),
        last_recat=rb.last_recat,
        last_op=rb.last_operation_type,
    )


def _deterministic_rot(recat: str, rng: np.random.Generator,
                       deterministic_rot: bool) -> float:
    rot_mean = cfg.ROT_MEAN.get(recat, 50)
    if deterministic_rot:
        return float(rot_mean)
    rot_std = cfg.ROT_STD.get(recat, 6)
    mu = np.log(rot_mean**2 / np.sqrt(rot_std**2 + rot_mean**2))
    sigma = np.sqrt(np.log(1 + (rot_std / rot_mean) ** 2))
    return float(rng.lognormal(mu, sigma))


def _merge_schedule_inputs(schedule_df: pd.DataFrame,
                           source_df: pd.DataFrame | None) -> pd.DataFrame:
    if source_df is None:
        return schedule_df.copy()
    missing = [c for c in ("earliest", "latest", "weight")
               if c not in schedule_df.columns and c in source_df.columns]
    if not missing:
        return schedule_df.copy()
    cols = ["id"] + missing
    return schedule_df.merge(
        source_df[cols].drop_duplicates("id"), on="id", how="left"
    )


def run_epoch(
    schedule_df: pd.DataFrame,
    until: float,
    current_time: float = 0.0,
    boundary=None,
    source_df: pd.DataFrame | None = None,
    noise_map: dict[str, float] | None = None,
    seed: int = 0,
    deterministic_rot: bool = True,
    already_executed: set[str] | None = None,
    disturbance_profile: dict[str, float] | None = None,
    rot_delta_profile: dict[str, float] | None = None,
    applied_disturbances: set[str] | None = None,
) -> EpochResult:
    """Execute the scheduled operations that start before ``until``.

    This is a segmented DES primitive for Phase 2C.1. It preserves the same
    start-to-start separation contract as ``run_single_des`` while stopping
    the controller at the next epoch boundary. If an operation starts before
    ``until`` and releases after it, the event is still returned so the
    controller can lock it out of later re-optimisation.
    """
    if schedule_df is None or len(schedule_df) == 0:
        return EpochResult(sim_time=float(until))

    noise_map = noise_map or {}
    disturbance_profile = disturbance_profile or {}
    rot_delta_profile = rot_delta_profile or {}
    applied_disturbances = set(applied_disturbances or set())
    already_executed = set(already_executed or set())
    rng = np.random.default_rng(seed)
    sched = _merge_schedule_inputs(schedule_df, source_df)
    sched = sched[~sched["id"].isin(already_executed)].copy()
    sched = sched.sort_values("scheduled_time").reset_index(drop=True)

    rwy_state = {
        "25R": _boundary_to_runway_state(boundary, "25R"),
        "25L": _boundary_to_runway_state(boundary, "25L"),
    }
    release_time = {
        "25R": boundary.runway_boundary("25R").runway_release_time
               if boundary is not None and not boundary.runway_boundary("25R").is_empty()
               else None,
        "25L": boundary.runway_boundary("25L").runway_release_time
               if boundary is not None and not boundary.runway_boundary("25L").is_empty()
               else None,
    }

    events: list[FlightEvent] = []
    for _, row in sched.iterrows():
        ac = row.to_dict()
        fid = ac["id"]
        rwy_key = ac["runway"]
        other_rwy = "25L" if rwy_key == "25R" else "25R"
        sched_time = float(ac["scheduled_time"])
        earliest = float(ac.get("earliest", ac.get("target", sched_time)))
        noisy_eta = max(0.0, earliest + float(noise_map.get(fid, 0.0)))

        start = max(float(current_time), sched_time, noisy_eta)
        wait_cause = "none"
        disturbance_delay = 0.0
        rot_delta = 0.0
        if fid in disturbance_profile and fid not in applied_disturbances:
            disturbance_delay = float(disturbance_profile[fid])
            start = max(start, sched_time + disturbance_delay)
            if disturbance_delay > 0:
                wait_cause = "disturbance"
        if fid in rot_delta_profile and fid not in applied_disturbances:
            rot_delta = max(0.0, float(rot_delta_profile[fid]))

        st = rwy_state[rwy_key]
        wake = cfg.RECAT_SAME_RWY.get((st.last_recat, ac["recat"]), 80)
        rot_prev = cfg.ROT_MEAN.get(st.last_recat, 50)
        same_ready = st.last_start + max(wake, rot_prev)
        if start < same_ready:
            start = same_ready
            wait_cause = "wake" if wake >= rot_prev else "rot"

        cst = rwy_state[other_rwy]
        cross = cfg.CROSS_RWY_SEP.get((cst.last_op, ac["operation"]), 0)
        cross_ready = cst.last_start + cross
        if cross > 0 and start < cross_ready:
            start = cross_ready
            if wait_cause == "none":
                wait_cause = "cross_rwy"

        rwy_available = release_time.get(rwy_key)
        if rwy_available is not None and start < float(rwy_available):
            start = float(rwy_available)
            if wait_cause == "none":
                wait_cause = "runway"

        if start >= float(until) - 1e-9:
            continue

        actual_rot = max(1.0, _deterministic_rot(ac["recat"], rng, deterministic_rot) + rot_delta)
        actual_end = start + actual_rot
        schedule_delay = max(0.0, sched_time - float(ac["target"]))
        execution_delay = max(0.0, start - float(ac["target"]))
        waiting_time = max(0.0, start - sched_time)
        if wait_cause == "none" and waiting_time > 0.1:
            wait_cause = "queue"

        event = FlightEvent(
            flight_id=fid,
            operation=ac["operation"],
            runway=rwy_key,
            scheduled_start=sched_time,
            actual_start=float(start),
            actual_end=float(actual_end),
            target_time=float(ac["target"]),
            actual_rot=float(actual_rot),
            waiting_time=float(waiting_time),
            schedule_delay=float(schedule_delay),
            execution_delay=float(execution_delay),
            wait_cause=wait_cause,
            disturbance_delay=float(disturbance_delay),
            rot_delta=float(rot_delta),
        )
        events.append(event)
        rwy_state[rwy_key] = RunwayState(
            last_start=event.actual_start,
            last_recat=ac["recat"],
            last_op=ac["operation"],
        )
        release_time[rwy_key] = event.actual_end

    last_by_rwy = {}
    for rwy_key in ("25R", "25L"):
        rwy_events = [e for e in events if e.runway == rwy_key]
        last_by_rwy[rwy_key] = max(rwy_events, key=lambda e: e.actual_start) if rwy_events else None

    return EpochResult(
        flight_events=events,
        executed_flights=[e.flight_id for e in events],
        last_flight_25R=last_by_rwy["25R"].flight_id if last_by_rwy["25R"] else None,
        last_flight_25L=last_by_rwy["25L"].flight_id if last_by_rwy["25L"] else None,
        runway_available_25R=release_time["25R"],
        runway_available_25L=release_time["25L"],
        actual_start={e.flight_id: e.actual_start for e in events},
        actual_end={e.flight_id: e.actual_end for e in events},
        sim_time=float(until),
        disturbance_applied=any(e.disturbance_delay != 0 or e.rot_delta != 0 for e in events),
        disturbed_flight_ids=[
            e.flight_id for e in events
            if e.disturbance_delay != 0 or e.rot_delta != 0
        ],
        planned_vs_actual={
            e.flight_id: (e.scheduled_start, e.actual_start)
            for e in events
        },
    )


def _aircraft_process(
    env: simpy.Environment,
    ac: dict,
    runways: dict[str, simpy.Resource],
    rwy_state: dict[str, RunwayState],
    stats: SimStats,
    noise_map: dict[str, float],
    deterministic_rot: bool = False,
):
    noisy_eta = ac["earliest"] + noise_map.get(ac["id"], 0)
    noisy_eta = max(0, noisy_eta)

    if env.now < noisy_eta:
        yield env.timeout(noisy_eta - env.now)

    stats.enter_queue(env.now)

    sched_time = ac["scheduled_time"]
    if env.now < sched_time:
        yield env.timeout(sched_time - env.now)

    rwy_key = ac["runway"]
    other_rwy = "25L" if rwy_key == "25R" else "25R"

    with runways[rwy_key].request() as req:
        yield req

        wait_cause = "none"

        # Same-runway separation: measured from leader's actual_start
        st = rwy_state[rwy_key]
        wake = cfg.RECAT_SAME_RWY.get((st.last_recat, ac["recat"]), 80)
        rot_prev = cfg.ROT_MEAN.get(st.last_recat, 50)
        same_wait = max(0, st.last_start + max(wake, rot_prev) - env.now)
        if same_wait > 0:
            yield env.timeout(same_wait)
            wait_cause = "wake" if wake >= rot_prev else "rot"

        # Cross-runway separation: measured from other runway's last actual_start
        cst = rwy_state[other_rwy]
        cross = cfg.CROSS_RWY_SEP.get((cst.last_op, ac["operation"]), 0)
        cross_wait = max(0, cst.last_start + cross - env.now)
        if cross_wait > 0:
            yield env.timeout(cross_wait)
            if wait_cause == "none":
                wait_cause = "cross_rwy"

        actual_start = env.now

        # Runway occupancy (stochastic or deterministic ROT)
        rot_mean = cfg.ROT_MEAN.get(ac["recat"], 50)
        rot_std = cfg.ROT_STD.get(ac["recat"], 6)

        if deterministic_rot:
            actual_rot = rot_mean
        else:
            mu = np.log(rot_mean**2 / np.sqrt(rot_std**2 + rot_mean**2))
            sigma = np.sqrt(np.log(1 + (rot_std / rot_mean) ** 2))
            actual_rot = np.random.lognormal(mu, sigma)

        # Record start time for next aircraft's separation check
        rwy_state[rwy_key] = RunwayState(
            last_start=actual_start,
            last_recat=ac["recat"],
            last_op=ac["operation"],
        )

        yield env.timeout(actual_rot)

        actual_end = env.now
        stats.leave_queue(actual_end)

        execution_delay = max(0, actual_start - ac["target"])
        schedule_delay = max(0, sched_time - ac["target"])
        waiting_time = max(0, actual_start - sched_time)

        stats.record(ac["id"], actual_start, execution_delay)

        if wait_cause == "none" and actual_start > sched_time + 0.1:
            wait_cause = "queue"

        stats.events.append(FlightEvent(
            flight_id=ac["id"],
            operation=ac["operation"],
            runway=rwy_key,
            scheduled_start=sched_time,
            actual_start=actual_start,
            actual_end=actual_end,
            target_time=ac["target"],
            actual_rot=actual_rot,
            waiting_time=waiting_time,
            schedule_delay=schedule_delay,
            execution_delay=execution_delay,
            wait_cause=wait_cause,
        ))


def run_single_des(
    schedule_df: pd.DataFrame,
    noise_map: dict[str, float],
    seed: int,
    deterministic_rot: bool = False,
) -> SimStats:
    np.random.seed(seed)
    env = simpy.Environment()

    runways = {
        "25R": simpy.Resource(env, capacity=1),
        "25L": simpy.Resource(env, capacity=1),
    }
    rwy_state = {
        "25R": RunwayState(),
        "25L": RunwayState(),
    }
    stats = SimStats()

    sorted_sched = schedule_df.sort_values("scheduled_time")
    for _, row in sorted_sched.iterrows():
        ac = row.to_dict()
        env.process(_aircraft_process(
            env, ac, runways, rwy_state, stats, noise_map,
            deterministic_rot=deterministic_rot,
        ))

    env.run()
    return stats


def run_monte_carlo(
    df: pd.DataFrame,
    schedule_df: pd.DataFrame,
    n_reps: int = cfg.DEFAULT_MC_REPS,
    noise_std: float = cfg.DEFAULT_NOISE_STD,
    base_seed: int = 0,
    progress_cb=None,
    deterministic_rot: bool = False,
) -> dict:
    """
    Run N Monte Carlo replications. Noise is applied only to arrival ETA
    (not scheduled_time) so all policies get the same noise per seed.
    """
    # Merge original earliest/target into schedule if missing
    if "earliest" not in schedule_df.columns:
        orig_cols = df[["id", "earliest", "target"]].drop_duplicates("id")
        schedule_df = schedule_df.merge(orig_cols, on="id", how="left", suffixes=("", "_orig"))
        if "earliest_orig" in schedule_df.columns:
            schedule_df["earliest"] = schedule_df["earliest_orig"]
            schedule_df.drop(columns=["earliest_orig", "target_orig"], inplace=True, errors="ignore")

    all_total_delays = []
    all_mean_delays = []
    all_max_delays = []
    all_p95_delays = []
    all_max_queues = []
    all_events = []

    for rep in range(n_reps):
        seed = base_seed + rep
        rng = np.random.default_rng(seed)
        noise_map = {ac_id: rng.normal(0, noise_std)
                     for ac_id in df["id"]}

        stats = run_single_des(
            schedule_df, noise_map, seed,
            deterministic_rot=deterministic_rot,
        )

        if len(stats.delays) > 0:
            all_total_delays.append(sum(stats.delays))
            all_mean_delays.append(np.mean(stats.delays))
            all_max_delays.append(max(stats.delays))
            all_p95_delays.append(np.percentile(stats.delays, 95))
        else:
            all_total_delays.append(0)
            all_mean_delays.append(0)
            all_max_delays.append(0)
            all_p95_delays.append(0)

        if stats.queue_log:
            all_max_queues.append(max(q for _, q in stats.queue_log))
        else:
            all_max_queues.append(0)

        all_events.append(stats.events)

        if progress_cb:
            progress_cb(rep + 1, n_reps)

    def _summarize(arr):
        a = np.array(arr)
        return {
            "mean": round(float(np.mean(a)), 2),
            "std": round(float(np.std(a, ddof=1)), 2) if len(a) > 1 else 0,
            "ci95": round(float(1.96 * np.std(a, ddof=1) / np.sqrt(len(a))), 2) if len(a) > 1 else 0,
            "min": round(float(np.min(a)), 2),
            "max": round(float(np.max(a)), 2),
        }

    return {
        "total_delay": _summarize(all_total_delays),
        "mean_delay": _summarize(all_mean_delays),
        "max_delay": _summarize(all_max_delays),
        "p95_delay": _summarize(all_p95_delays),
        "max_queue": _summarize(all_max_queues),
        "n_reps": n_reps,
        "noise_std": noise_std,
        "raw_total_delays": all_total_delays,
        "raw_mean_delays": all_mean_delays,
        "all_events": all_events,
    }
