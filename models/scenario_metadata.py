"""Scenario dataset metadata and deterministic fingerprint helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

import config as cfg


DATASET_COLUMNS = ["id", "recat", "operation", "runway", "earliest", "target", "latest", "weight"]
SCENARIO_VERSION = "1.0"
GENERATOR_VERSION = "scenario-generator-1"
MODEL_SEMANTICS_VERSION = "milp-des-v2"


@dataclass(frozen=True)
class ScenarioMetadata:
    scenario_id: str
    scenario_name: str
    scenario_version: str
    description: str
    purpose: str
    n_flights: int
    dataset_seed: int | None
    time_unit: str
    generated_at: str
    generator_version: str
    recat_distribution: dict[str, int]
    operation_distribution: dict[str, int]
    runway_distribution: dict[str, int]
    target_time_min: float
    target_time_max: float
    target_headway_min: float | None
    target_headway_median: float | None
    target_headway_max: float | None
    congestion_indicator: dict[str, Any]
    congestion_indicator_method: str
    dataset_fingerprint: str
    characteristics: str = ""
    comparison_guidance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScenarioDataset:
    flights: pd.DataFrame
    metadata: ScenarioMetadata


def canonical_dataset_records(flights: pd.DataFrame) -> list[dict[str, Any]]:
    missing = [column for column in DATASET_COLUMNS if column not in flights.columns]
    if missing:
        raise ValueError(f"Dataset missing required column(s): {missing}")
    df = flights[DATASET_COLUMNS].copy()
    df = df.sort_values("id").reset_index(drop=True)
    records: list[dict[str, Any]] = []
    for record in df.to_dict(orient="records"):
        clean = {}
        for key, value in record.items():
            if key in {"earliest", "target", "latest", "weight"}:
                clean[key] = round(float(value), 6)
            else:
                clean[key] = str(value)
        records.append(clean)
    return records


def dataset_fingerprint(flights: pd.DataFrame) -> str:
    payload = json.dumps(
        canonical_dataset_records(flights),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def attach_metadata(flights: pd.DataFrame, metadata: ScenarioMetadata) -> pd.DataFrame:
    out = flights.copy().reset_index(drop=True)
    out.attrs["scenario_metadata"] = metadata.to_dict()
    out.attrs["dataset_fingerprint"] = metadata.dataset_fingerprint
    return out


def metadata_from_flights(flights: pd.DataFrame) -> dict[str, Any]:
    metadata = dict(getattr(flights, "attrs", {}).get("scenario_metadata") or {})
    if metadata:
        return metadata
    fingerprint = dataset_fingerprint(flights)
    return {
        "scenario_id": "external_file",
        "scenario_name": "File CSV/Excel",
        "scenario_version": SCENARIO_VERSION,
        "description": "Dataset loaded from an external CSV/Excel file.",
        "purpose": "user_supplied",
        "n_flights": int(len(flights)),
        "dataset_seed": None,
        "time_unit": "seconds",
        "generated_at": "external_file",
        "generator_version": "external",
        "dataset_fingerprint": fingerprint,
        "congestion_indicator": {},
        "congestion_indicator_method": "not_computed_for_external_file",
    }


def distribution(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}


def headway_stats(flights: pd.DataFrame) -> tuple[float | None, float | None, float | None]:
    targets = sorted(float(v) for v in flights["target"].tolist())
    if len(targets) < 2:
        return None, None, None
    gaps = pd.Series([b - a for a, b in zip(targets[:-1], targets[1:])])
    return float(gaps.min()), float(gaps.median()), float(gaps.max())


def compute_congestion_indicator(flights: pd.DataFrame) -> dict[str, Any]:
    runway_pressure: dict[str, float] = {}
    conflict_count = 0
    for runway, group in flights.sort_values("target").groupby("runway"):
        records = group.to_dict(orient="records")
        if len(records) < 2:
            runway_pressure[str(runway)] = 0.0
            continue
        required_sum = 0.0
        for prev, cur in zip(records[:-1], records[1:]):
            required = max(
                cfg.RECAT_SAME_RWY.get((str(prev["recat"]), str(cur["recat"])), 80),
                cfg.ROT_MEAN.get(str(prev["recat"]), 50),
            )
            required_sum += required
            if float(cur["target"]) - float(prev["target"]) < required:
                conflict_count += 1
        span = max(1.0, float(records[-1]["target"]) - float(records[0]["target"]))
        runway_pressure[str(runway)] = round(required_sum / span, 3)
    demand_pressure = max(runway_pressure.values()) if runway_pressure else 0.0
    if demand_pressure < 0.65:
        level = "Thưa"
    elif demand_pressure < 1.0:
        level = "Trung bình"
    else:
        level = "Tắc nghẽn"
    return {
        "method": "sum_required_same_runway_service_time_divided_by_target_span",
        "runway_pressure": runway_pressure,
        "demand_pressure": round(float(demand_pressure), 3),
        "level": level,
        "target_order_conflict_count": int(conflict_count),
    }


def build_metadata(
    flights: pd.DataFrame,
    scenario_id: str,
    scenario_name: str,
    description: str,
    purpose: str,
    dataset_seed: int | None,
    characteristics: str,
    comparison_guidance: str,
) -> ScenarioMetadata:
    fingerprint = dataset_fingerprint(flights)
    h_min, h_med, h_max = headway_stats(flights)
    indicator = compute_congestion_indicator(flights)
    return ScenarioMetadata(
        scenario_id=scenario_id,
        scenario_name=scenario_name,
        scenario_version=SCENARIO_VERSION,
        description=description,
        purpose=purpose,
        n_flights=int(len(flights)),
        dataset_seed=None if dataset_seed is None else int(dataset_seed),
        time_unit="seconds",
        generated_at="1970-01-01T00:00:00+00:00",
        generator_version=GENERATOR_VERSION,
        recat_distribution=distribution(flights["recat"]),
        operation_distribution=distribution(flights["operation"]),
        runway_distribution=distribution(flights["runway"]),
        target_time_min=float(flights["target"].min()) if len(flights) else 0.0,
        target_time_max=float(flights["target"].max()) if len(flights) else 0.0,
        target_headway_min=h_min,
        target_headway_median=h_med,
        target_headway_max=h_max,
        congestion_indicator=indicator,
        congestion_indicator_method=str(indicator["method"]),
        dataset_fingerprint=fingerprint,
        characteristics=characteristics,
        comparison_guidance=comparison_guidance,
    )
