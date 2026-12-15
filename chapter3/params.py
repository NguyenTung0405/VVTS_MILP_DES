"""Chapter 3 v3 parameters (Bang 3.1) and per-pair Big-M (muc 3.4.6).

Naming is kept deliberately distinct from the legacy config:
  - CROSS_RWY_SEP (60/45)      -> R4 operational separation between a landing
                                  on 25R and a take-off on 25L (start-to-start).
  - CROSSING_DURATION (45)     -> R5 physical occupancy of 25L by one
                                  runway-crossing movement (tau_cross, AIP VVTS).
These are two different concepts and must never be mixed.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg

# ── R5 crossing parameters (Bang 3.1) ─────────────────────────────────────
TAXI_TO_CROSSING_DELTA = 90    # delta: taxi from 25R exit to 25L stop bar (s)
CROSSING_DURATION      = 45    # tau_cross: 25L occupancy of one crossing (s)
MAX_CROSSING_WAIT      = 300   # W_cross: service-level cap on q_i (s)
CROSSING_WAIT_WEIGHT   = 1.0   # lambda in objective (3.1)

# ── R4 operational cross-runway separation (spar, Bang 3.1) ───────────────
SEP_ARR_BEFORE_DEP = cfg.CROSS_RWY_SEP[("ARR", "DEP")]   # s_AD^par = 60 s
SEP_DEP_BEFORE_ARR = cfg.CROSS_RWY_SEP[("DEP", "ARR")]   # s_DA^par = 45 s

# ── Time window (muc 3.1: E_i = T_i, L_i = T_i + 600) ─────────────────────
LATE_WINDOW = 600              # L_i - T_i (s)

# ── Solver ────────────────────────────────────────────────────────────────
CBC_TIME_LIMIT = 60            # base time limit (s), muc 3.5.2


def wake_sep(recat_leader: str, recat_follower: str) -> float:
    """s_ij: same-runway wake/radar separation (RECAT-EU, seconds)."""
    return float(cfg.RECAT_SAME_RWY.get((recat_leader, recat_follower), 80))


def rot(recat: str) -> float:
    """ROT_i: runway occupancy time by RECAT group (seconds)."""
    return float(cfg.ROT_MEAN.get(recat, 50))


def same_rwy_sep(recat_leader: str, recat_follower: str) -> float:
    """Delta_ij = max(s_ij, ROT_i) — R3 combined separation."""
    return max(wake_sep(recat_leader, recat_follower), rot(recat_leader))


@dataclass(frozen=True)
class Chapter3Params:
    """All scenario parameters used by MILP, FCFS, DES and verify."""
    delta: float = TAXI_TO_CROSSING_DELTA
    tau_cross: float = CROSSING_DURATION
    w_cross: float = MAX_CROSSING_WAIT
    lam: float = CROSSING_WAIT_WEIGHT
    sep_ad: float = SEP_ARR_BEFORE_DEP
    sep_da: float = SEP_DEP_BEFORE_ARR
    enable_crossing: bool = True            # R5 on/off (co/khong R5)
    time_limit: int = CBC_TIME_LIMIT


# ── Per-pair Big-M (muc 3.4.6) ────────────────────────────────────────────

@dataclass(frozen=True)
class FlightWindows:
    """Bounds needed by the Big-M formulas for one flight."""
    E: float
    L: float
    rot: float


def c_min(fw: FlightWindows, p: Chapter3Params) -> float:
    """C_min(i) = E_i + ROT_i + delta."""
    return fw.E + fw.rot + p.delta


def c_max(fw: FlightWindows, p: Chapter3Params) -> float:
    """C_max(i) = L_i + ROT_i + delta + W_cross."""
    return fw.L + fw.rot + p.delta + p.w_cross


def big_m(fw_i: FlightWindows, fw_j: FlightWindows,
          family: str, p: Chapter3Params,
          delta_ij: float | None = None) -> float:
    """Big-M for one direction of one constraint family (muc 3.4.6).

    family:
      'R3_fwd'  : M_R3(i,j)   = max(0, L_i + Delta_ij - E_j)
      'R4_fwd'  : M_R4(i,j)   = max(0, L_i + s_AD - E_j)   (i=ARR, j=DEP)
      'R4_bwd'  : M_R4(j,i)   = max(0, L_j + s_DA - E_i)   (call with fw_i=ARR, fw_j=DEP)
      'R5b_1'   : M_R5b,1(i,j)= max(0, C_max(i) + tau - E_j)
      'R5b_2'   : M_R5b,2(i,j)= max(0, L_j + ROT_j - C_min(i))
      'R5c_1'   : M_R5c,1(i,k)= max(0, C_max(i) + tau - C_min(k))
      'R5c_2'   : M_R5c,2(i,k)= max(0, C_max(k) + tau - C_min(i))
    For 'R3_fwd' pass delta_ij = Delta_ij; the backward direction is the
    same formula with (i, j) swapped by the caller.
    """
    if family == "R3_fwd":
        assert delta_ij is not None
        return max(0.0, fw_i.L + delta_ij - fw_j.E)
    if family == "R4_fwd":
        return max(0.0, fw_i.L + p.sep_ad - fw_j.E)
    if family == "R4_bwd":
        return max(0.0, fw_j.L + p.sep_da - fw_i.E)
    if family == "R5b_1":
        return max(0.0, c_max(fw_i, p) + p.tau_cross - fw_j.E)
    if family == "R5b_2":
        return max(0.0, fw_j.L + fw_j.rot - c_min(fw_i, p))
    if family == "R5c_1":
        return max(0.0, c_max(fw_i, p) + p.tau_cross - c_min(fw_j, p))
    if family == "R5c_2":
        return max(0.0, c_max(fw_j, p) + p.tau_cross - c_min(fw_i, p))
    raise ValueError(f"Unknown Big-M family: {family}")
