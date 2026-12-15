"""Regression coverage for the first GUI rolling-horizon failure report."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox

from desktop.main_window import MainWindow
from models import plotting
from models import closed_loop
from models.des_simulator import EpochResult
from services.simulation_service import SimulationConfig, SimulationService


def _app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(autouse=True)
def _ensure_app():
    _app()


@pytest.fixture(scope="module")
def small_step_result():
    service = SimulationService()
    config = SimulationConfig(
        dataset_mode="sample",
        n_flights=20,
        policies=["fcfs", "milp_one_shot", "milp_rolling"],
        noise_profiles=["medium"],
        seed=1,
        rolling_step=5,
        freeze_horizon=10,
        lookahead_horizon=30,
        run_mode="single_experiment",
    )
    flights = service.flights_from_config(config)
    return service.run_from_config(config, flights=flights)


@pytest.fixture(scope="module")
def forced_partial_result():
    service = SimulationService()
    config = SimulationConfig(
        dataset_mode="sample",
        n_flights=20,
        policies=["fcfs", "milp_one_shot", "milp_rolling"],
        noise_profiles=["medium"],
        seed=1,
        rolling_step=100,
        freeze_horizon=100,
        lookahead_horizon=500,
        run_mode="single_experiment",
        max_epochs=1,
    )
    flights = service.flights_from_config(config)
    return service.run_from_config(config, flights=flights)


def _wait_for_worker(window: MainWindow, timeout_ms: int = 60000) -> None:
    app = _app()
    loop = QEventLoop()
    if window.worker_thread is not None:
        window.worker_thread.finished.connect(loop.quit)
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    app.processEvents()


def test_01_exact_gui_configuration_no_longer_false_no_progress(small_step_result):
    result = small_step_result
    rolling = result.policy_results["milp_rolling"]

    assert result.validation_summary["status"] == "completed"
    assert result.experiment_metadata["status"] == "completed"
    assert result.validation_summary["failed_policies"] == []
    assert rolling.success is True
    assert rolling.status == "completed"
    assert rolling.run_metadata["termination_reason"] is None
    assert rolling.metrics.n_executed == 20
    assert rolling.metrics.n_flights == 20
    assert rolling.metrics.violation_count == 0
    assert [event.flight_id for event in rolling.actual_events] == [f"F{i}" for i in range(1, 21)]
    assert rolling.solver_logs is not None
    idle_rows = rolling.solver_logs[
        (rolling.solver_logs["events_executed"] == 0)
        & rolling.solver_logs.get("next_meaningful_event_time").notna()
    ]
    assert len(idle_rows) > 0
    assert "no_progress" not in {v.get("type") for v in rolling.violations}


def test_02_small_step_gui_run_reports_success_after_time_jump(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    window = MainWindow(service=SimulationService())
    try:
        window.n_flights_spin.setValue(20)
        window.seed_spin.setValue(1)
        window.noise_combo.setCurrentText("medium")
        for key, checkbox in window.policy_checks.items():
            checkbox.setChecked(key in {"fcfs", "milp_one_shot", "milp_rolling"})
        window.rolling_step_spin.setValue(5)
        window.freeze_horizon_spin.setValue(10)
        window.lookahead_horizon_spin.setValue(30)
        window.generate_sample_data()
        window.start_run()
        _wait_for_worker(window)

        assert window.progress_bar.value() == 100
        assert window.run_state == "completed"
        assert window.status_label.text() == "Hoàn thành"
        assert "termination_reason=no_progress" not in window.log_text.toPlainText()
    finally:
        window.close()


def test_03_kpi_partial_result_is_marked_and_excluded_from_chart(forced_partial_result):
    window = MainWindow(service=SimulationService())
    try:
        window.display_result(forced_partial_result)
        metrics = window.reporting_tables.policy_metrics
        rolling = metrics[metrics["policy"] == "milp_rolling"].iloc[0]
        assert rolling["coverage_status"] == "partial"
        assert bool(rolling["comparison_eligible"]) is False

        fig = plotting.plot_policy_comparison(metrics, "total_delay")
        labels = [tick.get_text() for tick in fig.axes[0].get_xticklabels()]
        assert "milp_rolling" not in labels
        assert {"fcfs", "milp_one_shot"}.issubset(set(labels))
        assert "MILP rolling" in window.comparison_status_label.text()
        assert "Loại khỏi chart" in window.comparison_status_label.text()
    finally:
        window.close()


def test_04_rolling_tab_shows_failure_even_when_schedule_policy_is_not_rolling(forced_partial_result):
    window = MainWindow(service=SimulationService())
    try:
        window.display_result(forced_partial_result)
        fcfs_index = window.schedule_policy_combo.findData("fcfs")
        window.schedule_policy_combo.setCurrentIndex(fcfs_index)
        _app().processEvents()

        assert window.epoch_model.rowCount() > 0
        assert "termination_reason=max_epoch_exceeded" in window.rolling_status_label.text()
        assert "solver_status" in window.epoch_detail_text.toPlainText()
    finally:
        window.close()


def test_05_rolling_unit_labels_are_seconds_and_values_are_not_converted():
    window = MainWindow(service=SimulationService())
    try:
        labels = [child.text() for child in window.findChildren(QLabel)]
        assert "Rolling step (giây)" in labels
        assert "Freeze horizon (giây)" in labels
        assert "Lookahead horizon (giây)" in labels
        assert window.rolling_step_spin.suffix() == " s"
        assert window.rolling_step_spin.toolTip()
        assert window.freeze_horizon_spin.toolTip()
        assert window.lookahead_horizon_spin.toolTip()

        window.generate_sample_data()
        window.rolling_step_spin.setValue(5)
        window.freeze_horizon_spin.setValue(10)
        window.lookahead_horizon_spin.setValue(30)
        config = window.build_config()
        assert config.rolling_step == 5
        assert config.freeze_horizon == 10
        assert config.lookahead_horizon == 30
    finally:
        window.close()


def test_06_valid_seconds_rolling_configuration_completes_20_flights():
    service = SimulationService()
    config = SimulationConfig(
        dataset_mode="sample",
        n_flights=20,
        policies=["milp_rolling"],
        noise_profiles=["medium"],
        seed=1,
        rolling_step=100,
        freeze_horizon=100,
        lookahead_horizon=500,
        run_mode="single_experiment",
    )
    flights = service.flights_from_config(config)
    result = service.run_from_config(config, flights=flights)
    rolling = result.policy_results["milp_rolling"]

    assert result.validation_summary["status"] == "completed"
    assert rolling.success is True
    assert rolling.metrics.n_executed == 20
    assert rolling.metrics.violation_count == 0


def test_07_large_freeze_configuration_completes_without_solver_failure():
    service = SimulationService()
    config = SimulationConfig(
        dataset_mode="sample",
        n_flights=20,
        policies=["milp_rolling"],
        noise_profiles=["medium"],
        seed=1,
        rolling_step=300,
        freeze_horizon=600,
        lookahead_horizon=1800,
        run_mode="single_experiment",
    )
    flights = service.flights_from_config(config)
    result = service.run_from_config(config, flights=flights)
    rolling = result.policy_results["milp_rolling"]

    assert result.validation_summary["status"] == "completed"
    assert rolling.success is True
    assert rolling.metrics.n_executed == 20
    assert rolling.metrics.violation_count == 0
    assert rolling.run_metadata["termination_reason"] is None
    assert "solver_failure" not in {v.get("type") for v in rolling.violations}


def test_08_synthetic_deadlock_still_triggers_no_progress(monkeypatch):
    service = SimulationService()
    flights = service.generate_sample_data(4, seed=1)

    def no_event_epoch(*args, **kwargs):
        return EpochResult(sim_time=float(kwargs.get("until", 0.0)))

    monkeypatch.setattr(closed_loop, "run_epoch", no_event_epoch)
    result = closed_loop.run_closed_loop_zero_noise(
        flights,
        freeze_horizon=10,
        lookahead_horizon=30,
        rolling_step=5,
        time_limit=3,
        no_progress_epoch_limit=2,
    )

    assert result.success is False
    assert result.termination_reason == "no_progress"
    assert result.violations[0]["type"] == "no_progress"


def test_09_freeze_horizon_contract_allows_zero_and_rejects_negative():
    ok = SimulationConfig(
        policies=["milp_rolling"],
        noise_profiles=["medium"],
        freeze_horizon=0,
        lookahead_horizon=30,
        rolling_step=5,
    ).validate()
    assert ok.freeze_horizon == 0

    with pytest.raises(ValueError, match="freeze_horizon"):
        SimulationConfig(
            policies=["milp_rolling"],
            noise_profiles=["medium"],
            freeze_horizon=-1,
            lookahead_horizon=30,
            rolling_step=5,
        ).validate()

    with pytest.raises(ValueError, match="lookahead_horizon"):
        SimulationConfig(
            policies=["milp_rolling"],
            noise_profiles=["medium"],
            freeze_horizon=30,
            lookahead_horizon=30,
            rolling_step=5,
        ).validate()
