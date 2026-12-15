"""
Single source of truth for all MILP-DES model parameters.
VVTS dependent parallel runway (25R arrival / 25L departure, 365m apart).
"""

# ─── RECAT-EU categories ───────────────────────────────────────────────
RECAT_CATEGORIES = ["A", "B", "C", "D", "E", "F"]

# ─── Wake separation matrix (seconds) — same runway ───────────────────
# Rows = leader, Cols = follower.  Converted from RECAT-EU NM-based
# to time-based assuming ~140 kts approach speed.  Values are estimates
# suitable for academic simulation; not certified operational data.
RECAT_SAME_RWY = {
    ("A", "A"): 100, ("A", "B"): 100, ("A", "C"): 120, ("A", "D"): 140, ("A", "E"): 160, ("A", "F"): 180,
    ("B", "A"):  80, ("B", "B"):  80, ("B", "C"): 100, ("B", "D"): 120, ("B", "E"): 140, ("B", "F"): 160,
    ("C", "A"):  80, ("C", "B"):  80, ("C", "C"):  80, ("C", "D"): 100, ("C", "E"): 120, ("C", "F"): 140,
    ("D", "A"):  80, ("D", "B"):  80, ("D", "C"):  80, ("D", "D"):  80, ("D", "E"):  80, ("D", "F"): 100,
    ("E", "A"):  80, ("E", "B"):  80, ("E", "C"):  80, ("E", "D"):  80, ("E", "E"):  80, ("E", "F"):  80,
    ("F", "A"):  80, ("F", "B"):  80, ("F", "C"):  80, ("F", "D"):  80, ("F", "E"):  80, ("F", "F"):  80,
}

# ─── Cross-runway separation (seconds) ────────────────────────────────
# VVTS 25R/25L spacing = 365m < 760m → dependent parallel (ICAO Doc 9643).
CROSS_RWY_SEP = {
    ("ARR", "DEP"): 60,   # departure waits after arrival touchdown + roll
    ("DEP", "ARR"): 45,   # arrival waits after departure rotation + climb
}

# ─── Runway Occupancy Time (seconds) ──────────────────────────────────
ROT_MEAN = {"A": 60, "B": 58, "C": 55, "D": 50, "E": 48, "F": 45}
ROT_STD  = {"A":  9, "B":  8, "C":  7, "D":  6, "E":  5, "F":  5}

# ─── MILP parameters ──────────────────────────────────────────────────
MAX_DELAY = 600          # seconds (10 min) — upper bound on per-aircraft delay
BIG_M     = 10_000       # Big-M constant for disjunctive constraints
CBC_TIME_LIMIT = 60      # solver timeout (seconds)
EARLY_LIMIT    = 30      # how early an aircraft may land before its target (seconds)

# ─── Airport / runway ─────────────────────────────────────────────────
RUNWAYS = {"25R": "ARR", "25L": "DEP"}   # segregated mode
RUNWAY_FOR_OP = {"ARR": "25R", "DEP": "25L"}

# ─── Fleet mix at VVTS (RECAT proportions) ─────────────────────────────
VVTS_RECAT_MIX = {
    "A": 0.00,
    "B": 0.03,
    "C": 0.08,
    "D": 0.75,
    "E": 0.12,
    "F": 0.02,
}

# ─── Data generation ──────────────────────────────────────────────────
DEFAULT_N_AIRCRAFT   = 20
DEFAULT_ARRIVAL_RATE = 1 / 90   # aircraft/second → ~40 mvts/h
DEFAULT_OP_SPLIT     = 0.50     # 50 % arrival, 50 % departure

# ─── Monte Carlo / DES ────────────────────────────────────────────────
DEFAULT_MC_REPS    = 100
DEFAULT_NOISE_STD  = 90   # σ for Gaussian ETA noise (seconds)
DEFAULT_NOISE_LEVELS = [10, 20, 30, 45, 60]  # sensitivity sweep

# ─── Rolling horizon ──────────────────────────────────────────────────
HORIZON_WINDOW  = 3600    # 60-min optimisation window (seconds)
HORIZON_SLIDE   = 900     # 15-min slide step (seconds)

# ─── Environmental / KPI ──────────────────────────────────────────────
FUEL_KG_PER_MIN_DELAY = 12.0    # idle fuel burn A320-class (ICAO Engine Exhaust DB)
CO2_KG_PER_KG_FUEL    = 3.16    # stoichiometric kerosene→CO2

# ─── CPS ───────────────────────────────────────────────────────────────
DEFAULT_CPS_K = 3
