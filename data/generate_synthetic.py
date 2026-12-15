"""
Synthetic VVTS traffic generator — Poisson arrivals, RECAT-EU fleet mix.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
import sys, os

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


def generate_aircraft_data(
    n: int = cfg.DEFAULT_N_AIRCRAFT,
    seed: int = 42,
    arrival_rate: float = cfg.DEFAULT_ARRIVAL_RATE,
    op_split: float = cfg.DEFAULT_OP_SPLIT,
    early_buffer: int = cfg.EARLY_LIMIT,
    late_buffer: int = cfg.MAX_DELAY,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    cats = [c for c, p in cfg.VVTS_RECAT_MIX.items() if p > 0]
    probs = np.array([cfg.VVTS_RECAT_MIX[c] for c in cats])
    probs = probs / probs.sum()

    inter_arrivals = rng.exponential(1.0 / arrival_rate, size=n)
    targets = np.cumsum(inter_arrivals).astype(int)

    recats = rng.choice(cats, size=n, p=probs)
    ops = rng.choice(["ARR", "DEP"], size=n, p=[op_split, 1 - op_split])
    runways = [cfg.RUNWAY_FOR_OP[o] for o in ops]

    records = []
    for i in range(n):
        t = int(targets[i])
        records.append({
            "id": f"AC{i:03d}",
            "recat": recats[i],
            "operation": ops[i],
            "runway": runways[i],
            "earliest": max(0, t - early_buffer),
            "target": t,
            "latest": t + late_buffer,
            "weight": 1.0,
        })

    return pd.DataFrame(records)


def load_from_csv(filepath: str) -> pd.DataFrame:
    required = {"id", "recat", "operation", "earliest", "target", "latest"}
    df = pd.read_csv(filepath)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    if "runway" not in df.columns:
        df["runway"] = df["operation"].map(cfg.RUNWAY_FOR_OP)
    if "weight" not in df.columns:
        df["weight"] = 1.0
    return df


if __name__ == "__main__":
    df = generate_aircraft_data(20, seed=42)
    out = Path(__file__).resolve().parent / "sample_flights.csv"
    df.to_csv(out, index=False)
    print(f"Generated {len(df)} aircraft -> {out.name}")
    print(df.to_string(index=False))
