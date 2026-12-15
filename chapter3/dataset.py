"""Chapter 3 v3 datasets: 50 flights = 24 ARR (25R) + 26 DEP (25L).

Two scenarios, both with E_i = T_i and L_i = T_i + 600 s (muc 3.1):

  - "vvts" (MAIN, default): the observed VVTS instance derived from FR24
    data, 2026-06-26 17:00-18:30, real flight ids (VN136, VJ820, ...).
    Source: 08_VVTS_Data/fr24_manual/vvts_2026-06-26_1700-1830/processed/
    vvts_app_input.csv. A cached copy is kept in data/vvts_flights_50.csv.

  - "synthetic_stress": the seeded Poisson instance (FL000...) kept ONLY
    as a labelled synthetic stress-test scenario, never as the main
    Chapter 4 result.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from chapter3.params import LATE_WINDOW

N_ARR = 24
N_DEP = 26
DATASET_SEED = 20260101

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASET_PATH = _DATA_DIR / "chapter3_flights_50.csv"          # synthetic stress
VVTS_CACHE_PATH = _DATA_DIR / "vvts_flights_50.csv"           # main (cached copy)
VVTS_SOURCE_PATH = (
    Path(__file__).resolve().parents[3] / "08_VVTS_Data" / "fr24_manual"
    / "vvts_2026-06-26_1700-1830" / "processed" / "vvts_app_input.csv"
)

REQUIRED_COLUMNS = ("id", "recat", "operation", "runway",
                    "earliest", "target", "latest", "weight")


def generate_dataset(seed: int = DATASET_SEED,
                     mean_interval: float = 90.0) -> pd.DataFrame:
    """Generate the 50-flight instance (24 ARR + 26 DEP), Poisson-like flow."""
    rng = np.random.default_rng(seed)
    n = N_ARR + N_DEP

    ops = np.array(["ARR"] * N_ARR + ["DEP"] * N_DEP)
    rng.shuffle(ops)

    cats = [c for c, prob in cfg.VVTS_RECAT_MIX.items() if prob > 0]
    probs = np.array([cfg.VVTS_RECAT_MIX[c] for c in cats])
    probs = probs / probs.sum()
    recats = rng.choice(cats, size=n, p=probs)

    inter = rng.exponential(mean_interval, size=n)
    targets = np.cumsum(inter).round().astype(int) + 120

    rows = []
    for k in range(n):
        t = int(targets[k])
        rows.append({
            "id": f"FL{k:03d}",
            "recat": str(recats[k]),
            "operation": str(ops[k]),
            "runway": cfg.RUNWAY_FOR_OP[str(ops[k])],
            "earliest": t,                 # E_i = T_i
            "target": t,
            "latest": t + LATE_WINDOW,     # L_i = T_i + 600
            "weight": 1.0,
        })
    return pd.DataFrame(rows)


def validate_dataset(df: pd.DataFrame) -> list[str]:
    errs: list[str] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    n_arr = int((df["operation"] == "ARR").sum())
    n_dep = int((df["operation"] == "DEP").sum())
    if n_arr != N_ARR or n_dep != N_DEP:
        errs.append(f"expected {N_ARR} ARR + {N_DEP} DEP, got {n_arr} ARR + {n_dep} DEP")
    if len(df["id"]) != len(set(df["id"])):
        errs.append("duplicate flight ids")
    bad_rwy = df[~(((df["operation"] == "ARR") & (df["runway"] == "25R")) |
                   ((df["operation"] == "DEP") & (df["runway"] == "25L")))]
    if len(bad_rwy):
        errs.append(f"runway/operation mismatch for ids {list(bad_rwy['id'])}")
    if not (df["earliest"] == df["target"]).all():
        errs.append("E_i must equal T_i (Chapter 3 v3 assumption)")
    if not (df["latest"] == df["target"] + LATE_WINDOW).all():
        errs.append(f"L_i must equal T_i + {LATE_WINDOW}")
    return errs


def load_dataset(scenario: str = "vvts") -> pd.DataFrame:
    """Load a validated 50-flight instance.

    scenario = "vvts" (default): the MAIN observed VVTS/FR24 instance.
    scenario = "synthetic_stress": the seeded FL000... stress instance.
    """
    if scenario == "vvts":
        if VVTS_SOURCE_PATH.exists():
            df = pd.read_csv(VVTS_SOURCE_PATH, encoding="utf-8-sig")
            VVTS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(VVTS_CACHE_PATH, index=False)
        elif VVTS_CACHE_PATH.exists():
            df = pd.read_csv(VVTS_CACHE_PATH, encoding="utf-8-sig")
        else:
            raise FileNotFoundError(
                f"VVTS instance not found at {VVTS_SOURCE_PATH} "
                f"nor cached at {VVTS_CACHE_PATH}")
    elif scenario == "synthetic_stress":
        if DATASET_PATH.exists():
            df = pd.read_csv(DATASET_PATH)
        else:
            df = generate_dataset()
            DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(DATASET_PATH, index=False)
    else:
        raise ValueError(f"Unknown scenario: {scenario!r} "
                         f"(use 'vvts' or 'synthetic_stress')")
    errs = validate_dataset(df)
    if errs:
        raise ValueError(f"Dataset '{scenario}' invalid: " + "; ".join(errs))
    return df


if __name__ == "__main__":
    df = generate_dataset()
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    print(f"Wrote {len(df)} flights -> {DATASET_PATH}")
    print(df.head(10).to_string(index=False))
