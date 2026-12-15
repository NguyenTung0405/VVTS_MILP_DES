"""Reproducible scenario presets for VVTS MILP-DES experiments."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config as cfg
from models.milp_solver import verify_schedule
from models.policies import get_schedule
from models.scenario_metadata import (
    MODEL_SEMANTICS_VERSION,
    ScenarioDataset,
    attach_metadata,
    build_metadata,
)
from models.runtime_resources import resource_path


SCENARIOS = {
    "baseline_sparse": {
        "name": "Baseline thưa — kiểm tra chức năng",
        "purpose": "functional_baseline",
        "description": "Dataset thưa dùng để kiểm tra phần mềm hoạt động; không phải dữ liệu khai thác thực tế.",
        "characteristics": "Target time đủ thưa, RECAT D cố định, có cả ARR và DEP.",
        "comparison_guidance": "Có thể cho FCFS và MILP giống nhau; không dùng để chứng minh MILP tốt hơn FCFS.",
        "supported_counts": (20, 50, 100),
    },
    "congested_mixed": {
        "name": "Tắc nghẽn hỗn hợp RECAT — đánh giá chính sách",
        "purpose": "policy_evaluation",
        "description": "Dataset dày có nhiều xung đột separation và hỗn hợp RECAT để so sánh chính sách.",
        "characteristics": "Headway dày, ARR/DEP đan xen, ít nhất ba nhóm RECAT hợp lệ.",
        "comparison_guidance": "Phù hợp để single experiment và Monte Carlo; MILP có cơ hội đổi thứ tự.",
        "supported_counts": (20, 50, 100),
    },
    "optimization_witness": {
        "name": "Bộ chứng minh tối ưu MILP",
        "purpose": "optimization_witness",
        "description": "Fixture nhỏ cố định có brute-force proof cho nghiệm tối ưu MILP.",
        "characteristics": "5 chuyến, zero-noise, MILP strict better than FCFS.",
        "comparison_guidance": "Dùng để trình bày MILP không chỉ trả lại FCFS; không khẳng định mọi scenario đều thắng.",
        "supported_counts": (5,),
    },
}


def available_scenarios() -> dict[str, dict[str, Any]]:
    return {key: dict(value) for key, value in SCENARIOS.items()}


def generate_scenario_dataset(
    scenario_id: str = "baseline_sparse",
    n_flights: int = 20,
    dataset_seed: int | None = 0,
) -> ScenarioDataset:
    if scenario_id == "baseline_sparse":
        return _baseline_sparse(int(n_flights), int(dataset_seed or 0))
    if scenario_id == "congested_mixed":
        return _congested_mixed(int(n_flights), int(dataset_seed or 0))
    if scenario_id == "optimization_witness":
        return _optimization_witness()
    raise ValueError(f"Unknown scenario_id: {scenario_id!r}")


def _validate_count(scenario_id: str, n_flights: int) -> None:
    supported = SCENARIOS[scenario_id]["supported_counts"]
    if int(n_flights) not in supported:
        raise ValueError(f"{scenario_id} supports n_flights in {supported}, got {n_flights}")


def _baseline_sparse(n_flights: int, dataset_seed: int) -> ScenarioDataset:
    rows = []
    for k in range(1, int(n_flights) + 1):
        block = (k - 1) // 2
        operation = "ARR" if block % 2 == 0 else "DEP"
        runway = cfg.RUNWAY_FOR_OP[operation]
        target = (k - 1) * 120
        rows.append({
            "id": f"F{k:03d}" if n_flights > 20 else f"F{k}",
            "recat": "D",
            "operation": operation,
            "runway": runway,
            "earliest": float(target),
            "target": float(target),
            "latest": float(target + 1000),
            "weight": 1.0,
        })
    flights = pd.DataFrame(rows)
    meta = _metadata(
        flights,
        "baseline_sparse",
        dataset_seed,
    )
    return ScenarioDataset(attach_metadata(flights, meta), meta)


def _congested_mixed(n_flights: int, dataset_seed: int) -> ScenarioDataset:
    _validate_count("congested_mixed", n_flights)
    rng = np.random.default_rng(int(dataset_seed))
    recats = np.array(["B", "C", "D", "E"])
    probabilities = np.array([0.2, 0.3, 0.3, 0.2])
    op_pattern = ["ARR", "ARR", "DEP", "ARR", "DEP", "DEP", "ARR", "DEP"]
    rows = []
    target = 0
    for i in range(int(n_flights)):
        if i > 0:
            target += int(rng.integers(25, 46))
        operation = op_pattern[i % len(op_pattern)]
        recat = str(rng.choice(recats, p=probabilities))
        rows.append({
            "id": f"C{i + 1:03d}" if n_flights > 20 else f"C{i + 1}",
            "recat": recat,
            "operation": operation,
            "runway": cfg.RUNWAY_FOR_OP[operation],
            "earliest": float(target),
            "target": float(target),
            "latest": float(target + 1800),
            "weight": 1.0,
        })
    flights = pd.DataFrame(rows)
    meta = _metadata(flights, "congested_mixed", dataset_seed)
    return ScenarioDataset(attach_metadata(flights, meta), meta)


def _optimization_witness() -> ScenarioDataset:
    path = _scenario_dir() / "optimization_witness.csv"
    if not path.exists():
        raise FileNotFoundError(
            "Không tìm thấy resource scenario optimization_witness trong bản cài đặt."
        )
    flights = pd.read_csv(path)
    meta = _metadata(flights, "optimization_witness", None)
    return ScenarioDataset(attach_metadata(flights, meta), meta)


def _metadata(flights: pd.DataFrame, scenario_id: str, dataset_seed: int | None):
    spec = SCENARIOS[scenario_id]
    return build_metadata(
        flights,
        scenario_id=scenario_id,
        scenario_name=spec["name"],
        description=spec["description"],
        purpose=spec["purpose"],
        dataset_seed=dataset_seed,
        characteristics=spec["characteristics"],
        comparison_guidance=spec["comparison_guidance"],
    )


def _scenario_dir() -> Path:
    return resource_path("data", "scenarios")


def evaluate_sequence(flights: pd.DataFrame, order: tuple[str, ...] | list[str]) -> tuple[pd.DataFrame, float]:
    last = {"25R": None, "25L": None}
    source = {str(row["id"]): row for _, row in flights.iterrows()}
    rows = []
    objective = 0.0
    for flight_id in order:
        ac = source[str(flight_id)]
        runway = str(ac["runway"])
        other = "25L" if runway == "25R" else "25R"
        start = float(ac["target"])
        if last[runway] is not None:
            prev = last[runway]
            required = max(
                cfg.RECAT_SAME_RWY.get((prev["recat"], str(ac["recat"])), 80),
                cfg.ROT_MEAN.get(prev["recat"], 50),
            )
            start = max(start, prev["time"] + required)
        if last[other] is not None:
            prev = last[other]
            cross = cfg.CROSS_RWY_SEP.get((prev["operation"], str(ac["operation"])), 0)
            start = max(start, prev["time"] + cross)
        start = max(start, float(ac["earliest"]))
        if start > float(ac["latest"]) + 1e-9:
            return pd.DataFrame(), float("inf")
        delay = max(0.0, start - float(ac["target"]))
        objective += delay
        rows.append({
            "id": str(ac["id"]),
            "recat": str(ac["recat"]),
            "operation": str(ac["operation"]),
            "runway": runway,
            "target": float(ac["target"]),
            "scheduled_time": round(start, 1),
            "delay": round(delay, 1),
        })
        last[runway] = {"recat": str(ac["recat"]), "operation": str(ac["operation"]), "time": start}
    return pd.DataFrame(rows), round(float(objective), 1)


def brute_force_optimum(flights: pd.DataFrame) -> dict[str, Any]:
    ids = tuple(str(value) for value in flights["id"].tolist())
    best_order: tuple[str, ...] | None = None
    best_schedule = pd.DataFrame()
    best_objective = float("inf")
    all_optimal_orders: list[list[str]] = []
    for order in itertools.permutations(ids):
        schedule, objective = evaluate_sequence(flights, order)
        if objective < best_objective - 1e-9:
            best_order = order
            best_schedule = schedule
            best_objective = objective
            all_optimal_orders = [list(order)]
        elif abs(objective - best_objective) <= 1e-9:
            all_optimal_orders.append(list(order))
    return {
        "optimal_order": list(best_order or ()),
        "optimal_objective": round(float(best_objective), 1),
        "optimal_schedule": best_schedule,
        "all_optimal_orders": all_optimal_orders,
    }


def validate_optimization_witness() -> dict[str, Any]:
    dataset = _optimization_witness()
    flights = dataset.flights
    expected_path = _scenario_dir() / "optimization_witness_expected.json"
    if not expected_path.exists():
        raise FileNotFoundError(
            "Không tìm thấy resource scenario optimization_witness trong bản cài đặt."
        )
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    fcfs = get_schedule(flights, "FCFS")
    milp = get_schedule(flights, "MILP", time_limit=5, warm_start=True)
    if fcfs is None or milp is None:
        raise AssertionError("Witness schedule failed")
    brute = brute_force_optimum(flights)
    fcfs_order = fcfs["schedule"]["id"].tolist()
    milp_order = milp["schedule"]["id"].tolist()
    result = {
        "scenario_id": expected["scenario_id"],
        "flight_count": int(len(flights)),
        "fcfs_order": fcfs_order,
        "milp_order": milp_order,
        "optimal_order": brute["optimal_order"],
        "fcfs_objective": float(fcfs["objective"]),
        "milp_objective": float(milp["objective"]),
        "optimal_objective": float(brute["optimal_objective"]),
        "expected": expected,
        "fcfs_violations": verify_schedule(fcfs, flights),
        "milp_violations": verify_schedule(milp, flights),
        "all_optimal_orders": brute["all_optimal_orders"],
    }
    if abs(result["optimal_objective"] - float(expected["optimal_objective"])) > 0.5:
        raise AssertionError("Brute-force optimum changed")
    if abs(result["milp_objective"] - result["optimal_objective"]) > 0.5:
        raise AssertionError("MILP objective does not match brute-force optimum")
    if result["milp_objective"] >= result["fcfs_objective"]:
        raise AssertionError("MILP is not strictly better than FCFS on witness")
    return result


def write_optimization_witness_expected() -> None:
    dataset = _optimization_witness()
    flights = dataset.flights
    fcfs = get_schedule(flights, "FCFS")
    milp = get_schedule(flights, "MILP", time_limit=5, warm_start=True)
    brute = brute_force_optimum(flights)
    if fcfs is None or milp is None:
        raise RuntimeError("Cannot solve witness schedules")
    payload = {
        "scenario_id": "optimization_witness",
        "flight_count": int(len(flights)),
        "fcfs_order": fcfs["schedule"]["id"].tolist(),
        "optimal_order": milp["schedule"]["id"].tolist(),
        "fcfs_objective": float(fcfs["objective"]),
        "optimal_objective": float(brute["optimal_objective"]),
        "expected_improvement": float(fcfs["objective"] - brute["optimal_objective"]),
        "units": "seconds",
        "model_semantics_version": MODEL_SEMANTICS_VERSION,
        "all_bruteforce_optimal_orders": brute["all_optimal_orders"],
    }
    path = _scenario_dir() / "optimization_witness_expected.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
