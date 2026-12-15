import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.exporters import export_result_bundle
from models.reporting import build_reporting_tables
from models.scenario_generator import (
    brute_force_optimum,
    generate_scenario_dataset,
    validate_optimization_witness,
)
from models.scenario_metadata import DATASET_COLUMNS, dataset_fingerprint
from models.experiment_runner import RollingConfig, run_single_experiment
from services.simulation_service import SimulationConfig, SimulationService


def _run(flights, policies=("fcfs", "milp_one_shot")):
    return run_single_experiment(
        flights,
        list(policies),
        "zero",
        seed=0,
        rolling_config=RollingConfig(time_limit=5),
        dataset_metadata=flights.attrs.get("scenario_metadata"),
    )


def test_reproducible_rows_values_and_fingerprint():
    a = generate_scenario_dataset("congested_mixed", 20, 42)
    b = generate_scenario_dataset("congested_mixed", 20, 42)
    pd.testing.assert_frame_equal(a.flights[DATASET_COLUMNS], b.flights[DATASET_COLUMNS])
    assert a.metadata.dataset_fingerprint == b.metadata.dataset_fingerprint
    assert dataset_fingerprint(a.flights) == a.metadata.dataset_fingerprint


def test_dataset_seed_and_noise_seed_are_independent():
    service = SimulationService()
    cfg1 = SimulationConfig(
        scenario_id="congested_mixed",
        n_flights=20,
        dataset_seed=42,
        noise_seed=1,
        noise_profiles=["zero"],
        policies=["fcfs"],
    )
    cfg2 = SimulationConfig(
        scenario_id="congested_mixed",
        n_flights=20,
        dataset_seed=42,
        noise_seed=99,
        noise_profiles=["zero"],
        policies=["fcfs"],
    )
    f1 = service.flights_from_config(cfg1)
    f2 = service.flights_from_config(cfg2)
    assert f1.attrs["dataset_fingerprint"] == f2.attrs["dataset_fingerprint"]
    f3 = service.flights_from_config(
        SimulationConfig(scenario_id="congested_mixed", n_flights=20, dataset_seed=43)
    )
    assert f1.attrs["dataset_fingerprint"] != f3.attrs["dataset_fingerprint"]


def test_baseline_sparse_is_functional_baseline_zero_noise():
    dataset = generate_scenario_dataset("baseline_sparse", 20, 1)
    result = _run(dataset.flights)
    assert dataset.metadata.purpose == "functional_baseline"
    assert set(dataset.flights["operation"]) == {"ARR", "DEP"}
    for policy_result in result.policy_results.values():
        assert policy_result.success
        assert policy_result.metrics.n_executed == 20
        assert policy_result.metrics.violation_count == 0


def test_congested_mixed_canonical_has_conflicts_and_milp_not_worse():
    dataset = generate_scenario_dataset("congested_mixed", 20, 42)
    metadata = dataset.metadata
    assert len(metadata.recat_distribution) >= 3
    assert set(dataset.flights["operation"]) == {"ARR", "DEP"}
    assert metadata.congestion_indicator["target_order_conflict_count"] >= 2
    result = _run(dataset.flights)
    fcfs = result.policy_results["fcfs"]
    milp = result.policy_results["milp_one_shot"]
    assert fcfs.success and milp.success
    assert fcfs.metrics.violation_count == 0
    assert milp.metrics.violation_count == 0
    assert fcfs.metrics.total_delay > 0
    assert milp.metrics.total_delay <= fcfs.metrics.total_delay
    assert milp.metrics.total_delay < fcfs.metrics.total_delay
    assert fcfs.final_schedule["id"].tolist() != milp.final_schedule["id"].tolist()


def test_optimization_witness_matches_bruteforce_and_milp_strictly_improves():
    dataset = generate_scenario_dataset("optimization_witness")
    proof = validate_optimization_witness()
    brute = brute_force_optimum(dataset.flights)
    assert proof["optimal_objective"] == brute["optimal_objective"] == 450.0
    assert proof["fcfs_objective"] == 670.0
    assert proof["milp_objective"] == proof["optimal_objective"]
    assert proof["milp_objective"] < proof["fcfs_objective"]
    result = _run(dataset.flights)
    for policy_result in result.policy_results.values():
        assert policy_result.success
        assert policy_result.metrics.violation_count == 0
        actual = policy_result.final_schedule["actual_start"].round(1).tolist()
        planned = policy_result.final_schedule["planned_start"].round(1).tolist()
        assert actual == planned


def test_metadata_fields_and_distributions_sum_to_n():
    dataset = generate_scenario_dataset("congested_mixed", 50, 7)
    metadata = dataset.metadata.to_dict()
    required = {
        "scenario_id", "scenario_name", "scenario_version", "description",
        "purpose", "n_flights", "dataset_seed", "time_unit",
        "generator_version", "recat_distribution", "operation_distribution",
        "runway_distribution", "dataset_fingerprint",
    }
    assert required <= set(metadata)
    assert metadata["time_unit"] == "seconds"
    assert sum(metadata["recat_distribution"].values()) == 50
    assert sum(metadata["operation_distribution"].values()) == 50
    assert sum(metadata["runway_distribution"].values()) == 50


def test_export_contains_input_dataset_and_scenario_metadata(tmp_path):
    dataset = generate_scenario_dataset("congested_mixed", 20, 42)
    result = _run(dataset.flights)
    manifest = export_result_bundle(result, tmp_path, export_png=False)
    assert manifest.success, manifest.failed_files
    assert (tmp_path / "input_dataset.csv").exists()
    assert (tmp_path / "scenario_metadata.json").exists()
    payload = json.loads((tmp_path / "scenario_metadata.json").read_text(encoding="utf-8"))
    keys = {row["key"] for row in payload}
    assert "scenario_id" in keys
    assert "dataset_fingerprint" in keys


def test_reporting_rejects_mismatched_policy_fingerprints():
    dataset = generate_scenario_dataset("baseline_sparse", 20, 1)
    result = _run(dataset.flights)
    result.policy_results["fcfs"].run_metadata["dataset_fingerprint"] = "a"
    result.policy_results["milp_one_shot"].run_metadata["dataset_fingerprint"] = "b"
    with pytest.raises(ValueError, match="different dataset fingerprints"):
        build_reporting_tables(experiment_result=result)
