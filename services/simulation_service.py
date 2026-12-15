"""
Phase 2E.1 service layer for desktop execution.

This module is intentionally free of PySide6/widget imports. The GUI calls this
service from a worker thread and receives structured core result objects.
"""

from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from models.exporters import export_result_bundle
from models.experiment_runner import (
    ExperimentResult,
    FlightDisturbance,
    MonteCarloResult,
    NoiseProfile,
    PolicyResult,
    RollingConfig,
    generate_disturbances,
    get_noise_profile,
    run_monte_carlo as core_run_monte_carlo,
    run_policy,
)
from models.scenario_generator import generate_scenario_dataset
from models.scenario_metadata import dataset_fingerprint, metadata_from_flights


POLICIES = ("fcfs", "cps3", "milp_one_shot", "milp_rolling")
NOISE_PROFILES = ("zero", "low", "medium", "high")
RUN_MODES = ("single_experiment", "monte_carlo")
DATASET_MODES = ("sample", "scenario", "file")


class SimulationValidationError(ValueError):
    """Raised when a desktop simulation configuration is invalid."""


class SimulationCancelled(Exception):
    """Raised when cancellation is requested at a safe checkpoint."""

    def __init__(self, message: str = "Simulation cancelled", partial_result: Any = None):
        super().__init__(message)
        self.partial_result = partial_result


@dataclass(frozen=True)
class SimulationError:
    message: str
    error_type: str
    detail: str = ""


@dataclass
class CancellationToken:
    _event: threading.Event = field(default_factory=threading.Event)

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()


@dataclass(frozen=True)
class SimulationConfig:
    dataset_mode: str = "scenario"
    scenario_id: str = "baseline_sparse"
    input_file: str | None = None
    n_flights: int = 20
    policies: list[str] = field(default_factory=lambda: list(POLICIES))
    noise_profiles: list[str] = field(default_factory=lambda: ["medium"])
    seed: int = 100
    dataset_seed: int | None = None
    noise_seed: int | None = None
    base_noise_seed: int | None = None
    n_replications: int = 1
    rolling_step: float = 100.0
    freeze_horizon: float = 100.0
    lookahead_horizon: float = 500.0
    run_mode: str = "single_experiment"
    time_limit: int = 3
    max_epochs: int | None = None

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "SimulationConfig":
        values = dict(data)
        if "n_flights" in values:
            values["n_flights"] = int(values["n_flights"])
        if "seed" in values:
            values["seed"] = int(values["seed"])
        for key in ("dataset_seed", "noise_seed", "base_noise_seed"):
            if key in values and values[key] is not None:
                values[key] = int(values[key])
        if "n_replications" in values:
            values["n_replications"] = int(values["n_replications"])
        for key in ("rolling_step", "freeze_horizon", "lookahead_horizon"):
            if key in values:
                values[key] = float(values[key])
        if "time_limit" in values:
            values["time_limit"] = int(values["time_limit"])
        if values.get("max_epochs") in {"", None}:
            values["max_epochs"] = None
        elif "max_epochs" in values:
            values["max_epochs"] = int(values["max_epochs"])
        return cls(**values)

    def validate(self) -> "SimulationConfig":
        if self.dataset_mode not in DATASET_MODES:
            raise SimulationValidationError(f"dataset_mode khong hop le: {self.dataset_mode!r}")
        if self.dataset_mode == "file" and not self.input_file:
            raise SimulationValidationError("Can chon input_file khi dataset_mode='file'")
        if self.n_flights <= 0:
            raise SimulationValidationError("n_flights phai > 0")
        if not self.policies:
            raise SimulationValidationError("Can chon it nhat mot policy")
        invalid_policies = sorted(set(p.lower() for p in self.policies) - set(POLICIES))
        if invalid_policies:
            raise SimulationValidationError(f"Policy khong ho tro: {invalid_policies}")
        if not self.noise_profiles:
            raise SimulationValidationError("Can chon it nhat mot noise profile")
        invalid_profiles = sorted(set(self.noise_profiles) - set(NOISE_PROFILES))
        if invalid_profiles:
            raise SimulationValidationError(f"Noise profile khong ho tro: {invalid_profiles}")
        if self.n_replications <= 0:
            raise SimulationValidationError("n_replications phai > 0")
        if self.rolling_step <= 0:
            raise SimulationValidationError("rolling_step phai > 0")
        if self.freeze_horizon < 0:
            raise SimulationValidationError("freeze_horizon phai >= 0")
        if self.lookahead_horizon <= self.freeze_horizon:
            raise SimulationValidationError("lookahead_horizon phai > freeze_horizon")
        if self.time_limit <= 0:
            raise SimulationValidationError("time_limit phai > 0")
        if self.run_mode not in RUN_MODES:
            raise SimulationValidationError(f"run_mode khong hop le: {self.run_mode!r}")
        return self

    @property
    def resolved_dataset_seed(self) -> int:
        return int(self.seed if self.dataset_seed is None else self.dataset_seed)

    @property
    def resolved_noise_seed(self) -> int:
        return int(self.seed if self.noise_seed is None else self.noise_seed)

    @property
    def resolved_base_noise_seed(self) -> int:
        return int(self.resolved_noise_seed if self.base_noise_seed is None else self.base_noise_seed)

    def rolling_config(self) -> RollingConfig:
        return RollingConfig(
            freeze_horizon=float(self.freeze_horizon),
            lookahead_horizon=float(self.lookahead_horizon),
            rolling_step=float(self.rolling_step),
            time_limit=int(self.time_limit),
            max_epochs=self.max_epochs,
        )


def structured_error(exc: Exception) -> SimulationError:
    return SimulationError(
        message=str(exc) or type(exc).__name__,
        error_type=type(exc).__name__,
        detail=traceback.format_exc(),
    )


class SimulationService:
    def generate_sample_data(self, n_flights: int, seed: int = 0) -> pd.DataFrame:
        return self.generate_scenario_data("baseline_sparse", n_flights, seed).flights

    def generate_scenario_data(
        self,
        scenario_id: str,
        n_flights: int = 20,
        dataset_seed: int | None = 0,
    ):
        if int(n_flights) <= 0:
            raise SimulationValidationError("n_flights phai > 0")
        return generate_scenario_dataset(scenario_id, int(n_flights), dataset_seed)

    def load_input_data(self, input_file: str | Path) -> pd.DataFrame:
        path = Path(input_file)
        if not path.exists():
            raise SimulationValidationError(f"Khong tim thay file: {path}")
        if path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)
        required = {"id", "recat", "operation", "runway", "earliest", "target", "latest", "weight"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise SimulationValidationError(f"File du lieu thieu cot: {missing}")
        df = df.reset_index(drop=True)
        metadata = metadata_from_flights(df)
        df.attrs["scenario_metadata"] = metadata
        df.attrs["dataset_fingerprint"] = metadata.get("dataset_fingerprint") or dataset_fingerprint(df)
        return df

    def flights_from_config(self, config: SimulationConfig) -> pd.DataFrame:
        config.validate()
        if config.dataset_mode == "file":
            return self.load_input_data(config.input_file)
        scenario_id = "baseline_sparse" if config.dataset_mode == "sample" else config.scenario_id
        return self.generate_scenario_data(scenario_id, config.n_flights, config.resolved_dataset_seed).flights

    def run_from_config(
        self,
        config: SimulationConfig,
        progress_callback: Callable[[int, int, dict], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        flights: pd.DataFrame | None = None,
    ) -> ExperimentResult | MonteCarloResult:
        config.validate()
        flights = flights.copy().reset_index(drop=True) if flights is not None else self.flights_from_config(config)
        dataset_metadata = metadata_from_flights(flights)
        flights.attrs["scenario_metadata"] = dataset_metadata
        flights.attrs["dataset_fingerprint"] = dataset_metadata.get("dataset_fingerprint")
        if config.run_mode == "monte_carlo":
            return self.run_monte_carlo(
                flights,
                config.policies,
                config.noise_profiles,
                tuple(config.resolved_base_noise_seed + i for i in range(config.n_replications)),
                config.rolling_config(),
                progress_callback=progress_callback,
                log_callback=log_callback,
                cancel_check=cancel_check,
            )
        return self.run_single_experiment(
            flights,
            config.policies,
            config.noise_profiles[0],
            config.resolved_noise_seed,
            config.rolling_config(),
            progress_callback=progress_callback,
            log_callback=log_callback,
            cancel_check=cancel_check,
        )

    def run_single_experiment(
        self,
        flights: pd.DataFrame,
        policies: list[str],
        noise_profile: str | NoiseProfile,
        seed: int,
        rolling_config: RollingConfig,
        progress_callback: Callable[[int, int, dict], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> ExperimentResult:
        profile = get_noise_profile(noise_profile)
        flights_df = flights.copy().reset_index(drop=True)
        dataset_metadata = metadata_from_flights(flights)
        flights_df.attrs["scenario_metadata"] = dataset_metadata
        flights_df.attrs["dataset_fingerprint"] = dataset_metadata.get("dataset_fingerprint")
        policy_keys = [p.lower() for p in policies]
        self._log(log_callback, f"[INFO] Da tao/nap {len(flights_df)} chuyen bay")
        disturbances = generate_disturbances(flights_df, profile, int(seed))
        policy_results: dict[str, PolicyResult] = {}
        total = len(policy_keys)

        for index, policy in enumerate(policy_keys):
            self._check_cancel(cancel_check, self._partial_experiment(
                flights_df, profile, seed, disturbances, policy_results,
                rolling_config, status="cancelled", dataset_metadata=dataset_metadata,
            ))
            self._log(log_callback, f"[INFO] Bat dau policy {policy}")
            result = run_policy(flights_df, policy, disturbances, rolling_config)
            result.run_metadata["dataset_fingerprint"] = dataset_metadata.get("dataset_fingerprint")
            result.run_metadata["scenario_id"] = dataset_metadata.get("scenario_id")
            result.run_metadata["dataset_seed"] = dataset_metadata.get("dataset_seed")
            policy_results[policy] = result
            if not self._policy_completed(result):
                reason = result.run_metadata.get("termination_reason") or result.status
                self._log(
                    log_callback,
                    f"[WARNING] Policy {policy} khong thanh cong: "
                    f"status={result.status}, termination_reason={reason}, "
                    f"n_executed={result.metrics.n_executed}/{result.metrics.n_flights}, "
                    f"violation_count={result.metrics.violation_count}",
                )
            self._log(log_callback, f"[INFO] Hoan thanh {index + 1}/{total} policy")
            self._progress(progress_callback, index + 1, total, {
                "policy": policy,
                "success": result.success,
                "status": result.status,
            })

        return self._partial_experiment(
            flights_df, profile, seed, disturbances, policy_results,
            rolling_config, status=self._aggregate_experiment_status(policy_results),
            dataset_metadata=dataset_metadata,
        )

    def run_monte_carlo(
        self,
        flights: pd.DataFrame,
        policies: list[str],
        noise_profiles: list[str],
        seeds: list[int] | tuple[int, ...],
        rolling_config: RollingConfig,
        progress_callback: Callable[[int, int, dict], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> MonteCarloResult:
        self._log(log_callback, "[INFO] Bat dau Monte Carlo")
        dataset_metadata = metadata_from_flights(flights)

        def wrapped_progress(done: int, total: int, row: dict) -> None:
            self._progress(progress_callback, done, total, row)
            self._log(log_callback, f"[INFO] Monte Carlo {done}/{total}: {row.get('policy')} {row.get('status')}")

        result = core_run_monte_carlo(
            flights,
            [p.lower() for p in policies],
            noise_profiles,
            seeds=tuple(int(seed) for seed in seeds),
            rolling_config=rolling_config,
            progress_callback=wrapped_progress,
            cancel_check=cancel_check,
            dataset=f"desktop_{len(flights)}",
            dataset_fingerprint=dataset_metadata.get("dataset_fingerprint"),
            dataset_seed=dataset_metadata.get("dataset_seed"),
        )
        if result.status == "cancelled":
            raise SimulationCancelled("Monte Carlo da dung", partial_result=result)
        return result

    def export_results(self, result: Any, output_dir: str | Path, options: dict | None = None):
        options = dict(options or {})
        self._log(options.get("log_callback"), "[INFO] Bat dau xuat ket qua")
        return export_result_bundle(
            result,
            output_dir,
            export_csv=options.get("export_csv", True),
            export_excel=options.get("export_excel", True),
            export_png=options.get("export_png", True),
            export_json=options.get("export_json", True),
            selected_metrics=options.get("selected_metrics"),
        )

    def _partial_experiment(
        self,
        flights: pd.DataFrame,
        profile: NoiseProfile,
        seed: int,
        disturbances: list[FlightDisturbance],
        policy_results: dict[str, PolicyResult],
        rolling_config: RollingConfig,
        status: str,
        dataset_metadata: dict | None = None,
    ) -> ExperimentResult:
        failed_policies = [
            name for name, result in policy_results.items()
            if not self._policy_completed(result)
        ]
        validation_summary = {
            "n_policies": len(policy_results),
            "success_count": sum(1 for result in policy_results.values() if self._policy_completed(result)),
            "failed_policies": failed_policies,
            "status": status,
            "violation_count_by_policy": {
                name: result.metrics.violation_count
                for name, result in policy_results.items()
            },
            "n_executed_by_policy": {
                name: result.metrics.n_executed
                for name, result in policy_results.items()
            },
        }
        input_flights = flights.copy().reset_index(drop=True)
        if dataset_metadata:
            input_flights.attrs["scenario_metadata"] = dataset_metadata
            input_flights.attrs["dataset_fingerprint"] = dataset_metadata.get("dataset_fingerprint")
        return ExperimentResult(
            experiment_metadata={
                "created_at": datetime.now(timezone.utc).isoformat(),
                "phase": "2E.1",
                "status": status,
                "policies": list(policy_results.keys()),
                "rolling_config": rolling_config.__dict__,
                "scenario": dataset_metadata or {},
                "scenario_id": (dataset_metadata or {}).get("scenario_id"),
                "scenario_version": (dataset_metadata or {}).get("scenario_version"),
                "dataset_seed": (dataset_metadata or {}).get("dataset_seed"),
                "noise_seed": int(seed),
                "dataset_fingerprint": (dataset_metadata or {}).get("dataset_fingerprint"),
                "n_flights": int(len(flights)),
            },
            input_flights=input_flights,
            noise_profile=profile,
            seed=int(seed),
            disturbances=tuple(disturbances),
            policy_results=dict(policy_results),
            validation_summary=validation_summary,
        )

    @staticmethod
    def _policy_completed(result: PolicyResult) -> bool:
        return (
            bool(result.success)
            and int(result.metrics.n_executed) == int(result.metrics.n_flights)
            and int(result.metrics.violation_count) == 0
        )

    @classmethod
    def _aggregate_experiment_status(cls, policy_results: dict[str, PolicyResult]) -> str:
        if not policy_results:
            return "completed"
        if all(cls._policy_completed(result) for result in policy_results.values()):
            return "completed"
        return "completed_with_errors"

    @staticmethod
    def _log(callback: Callable[[str], None] | None, message: str) -> None:
        if callback is not None:
            callback(message)

    @staticmethod
    def _progress(callback: Callable[[int, int, dict], None] | None, done: int, total: int, payload: dict) -> None:
        if callback is not None:
            callback(int(done), int(total), dict(payload))

    @staticmethod
    def _check_cancel(cancel_check: Callable[[], bool] | None, partial_result: Any = None) -> None:
        if cancel_check is not None and cancel_check():
            raise SimulationCancelled("Da dung tac vu", partial_result=partial_result)
