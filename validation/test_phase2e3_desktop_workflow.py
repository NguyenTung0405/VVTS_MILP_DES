"""Phase 2E.3 desktop workflow tests."""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from desktop.main_window import MainWindow
from services.simulation_service import SimulationConfig, SimulationService


def _app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(autouse=True)
def _ensure_app():
    _app()


def _wait_for_thread(window: MainWindow, attr: str = "worker_thread", timeout_ms: int = 30000):
    app = _app()
    thread = getattr(window, attr)
    if thread is None:
        return
    loop = QEventLoop()
    thread.finished.connect(loop.quit)
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    app.processEvents()


def _valid_flights(n: int = 4) -> pd.DataFrame:
    return SimulationService().generate_sample_data(n, seed=1)


class _SlowService(SimulationService):
    def run_from_config(self, config, progress_callback=None, log_callback=None, cancel_check=None, flights=None):
        for idx in range(20):
            if cancel_check and cancel_check():
                from services.simulation_service import SimulationCancelled

                raise SimulationCancelled("cancelled", partial_result=None)
            if progress_callback:
                progress_callback(idx + 1, 20, {"step": idx + 1})
            time.sleep(0.01)
        return super().run_from_config(
            config,
            progress_callback=progress_callback,
            log_callback=log_callback,
            cancel_check=cancel_check,
            flights=flights,
        )


class _ErrorService(SimulationService):
    def run_from_config(self, config, progress_callback=None, log_callback=None, cancel_check=None, flights=None):
        raise RuntimeError("solver failed")


class _ExportService(SimulationService):
    def __init__(self, manifest):
        super().__init__()
        self.manifest = manifest
        self.calls = []

    def export_results(self, result, output_dir, options):
        self.calls.append((result, Path(output_dir), dict(options)))
        return self.manifest


def test_01_input_file_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    valid = tmp_path / "valid.csv"
    invalid = tmp_path / "invalid.csv"
    _valid_flights(4).to_csv(valid, index=False)
    pd.DataFrame({"id": ["F1"], "target": [0]}).to_csv(invalid, index=False)

    window = MainWindow(service=SimulationService())
    try:
        window.load_input_file(valid)
        assert window.current_input_flights is not None
        assert len(window.current_input_flights) == 4
        old = window.current_input_flights.copy()

        window.load_input_file(invalid)
        assert window.current_input_flights.equals(old)
        assert "File dữ liệu không hợp lệ" in window.log_text.toPlainText()
    finally:
        window.close()


def test_02_ui_configuration_validation(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    window = MainWindow(service=SimulationService())
    try:
        window.start_run()
        assert window.worker_thread is None
        assert window.run_state == "idle"

        window.generate_sample_data()
        for checkbox in window.policy_checks.values():
            checkbox.setChecked(False)
        window.start_run()
        assert window.worker_thread is None

        window.policy_checks["fcfs"].setChecked(True)
        window.rolling_step_spin.setRange(0.0, 10000.0)
        window.rolling_step_spin.setValue(0.0)
        window.start_run()
        assert window.worker_thread is None

        window.rolling_step_spin.setValue(100.0)
        window.lookahead_horizon_spin.setValue(window.freeze_horizon_spin.value())
        window.start_run()
        assert window.worker_thread is None

        window.lookahead_horizon_spin.setValue(500.0)
        window.replications_spin.setRange(0, 1000)
        window.replications_spin.setValue(0)
        window.start_run()
        assert window.worker_thread is None
    finally:
        window.close()


def test_03_single_run_workflow(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    window = MainWindow(service=SimulationService())
    try:
        window.n_flights_spin.setValue(20)
        window.seed_spin.setValue(31)
        window.noise_combo.setCurrentText("medium")
        window.generate_sample_data()
        window.start_run()
        assert window.run_state == "running"
        _wait_for_thread(window)
        assert window.run_state == "completed"
        assert window.current_result is not None
        assert window.current_config is not None
        assert window.export_button.isEnabled()
        assert window.input_flights_model.rowCount() == 20
        assert window.kpi_model.rowCount() == 4
    finally:
        window.close()


def test_04_monte_carlo_workflow(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    window = MainWindow(service=SimulationService())
    try:
        window.n_flights_spin.setValue(20)
        window.seed_spin.setValue(41)
        window.run_mode_combo.setCurrentText("monte_carlo")
        window.replications_spin.setValue(2)
        for profile, checkbox in window.noise_checks.items():
            checkbox.setChecked(profile in {"zero", "medium"})
        window.generate_sample_data()
        window.start_run()
        _wait_for_thread(window, timeout_ms=90000)
        assert window.run_state == "completed"
        assert window.current_config.run_mode == "monte_carlo"
        assert set(window.current_config.noise_profiles) == {"zero", "medium"}
        assert window.progress_bar.value() == 100
        assert window.reporting_tables is not None
        assert len(window.reporting_tables.monte_carlo_summary) > 0
        assert len(window.reporting_tables.paired_summary) > 0
        assert window.comparison_chart_panel.canvas is not None
    finally:
        window.close()


def test_05_cancellation_workflow(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    window = MainWindow(service=_SlowService())
    try:
        window.generate_sample_data()
        window.start_run()
        QTimer.singleShot(30, window.stop_run)
        _wait_for_thread(window)
        assert window.run_state == "cancelled"
        assert window.run_button.isEnabled()
        assert not window.stop_button.isEnabled()
        assert "Đã dừng" in window.log_text.toPlainText()
    finally:
        window.close()


def test_06_error_workflow(monkeypatch):
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: messages.append(args))
    window = MainWindow(service=_ErrorService())
    try:
        window.generate_sample_data()
        window.start_run()
        _wait_for_thread(window)
        assert window.run_state == "error"
        assert messages
        assert "solver failed" in window.log_text.toPlainText()
        assert window.run_button.isEnabled()
    finally:
        window.close()


def test_07_export_workflow(monkeypatch, tmp_path):
    success_manifest = type("Manifest", (), {
        "success": True,
        "created_files": ["a.csv", "b.json"],
        "failed_files": [],
        "output_dir": str(tmp_path),
    })()
    failure_manifest = type("Manifest", (), {
        "success": False,
        "created_files": ["a.csv"],
        "failed_files": [{"path": "b.png", "message": "boom"}],
        "output_dir": str(tmp_path),
    })()
    info_calls = []
    warning_calls = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(tmp_path))
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: info_calls.append(args))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: warning_calls.append(args))

    window = MainWindow(service=_ExportService(success_manifest))
    try:
        window.current_result = {"ok": True}
        window.set_run_state("completed")
        window.export_results()
        assert window.run_state == "exporting"
        _wait_for_thread(window, "export_thread")
        assert info_calls
        assert window.run_state == "completed"

        window.service = _ExportService(failure_manifest)
        window.export_results()
        _wait_for_thread(window, "export_thread")
        assert warning_calls
        assert "Export failed files" in window.log_text.toPlainText()
    finally:
        window.close()


def test_08_repeated_runs(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    window = MainWindow(service=SimulationService())
    try:
        for n_flights, seed in [(20, 51), (100, 52)]:
            window.n_flights_spin.setValue(n_flights)
            window.seed_spin.setValue(seed)
            for key, checkbox in window.policy_checks.items():
                checkbox.setChecked(key in {"fcfs", "cps3"})
            window.generate_sample_data()
            window.start_run()
            _wait_for_thread(window, timeout_ms=90000)
            assert window.run_state == "completed"
            assert window.input_flights_model.rowCount() == n_flights
            assert window.worker_thread is None
        assert window.input_flights_model.rowCount() == 100
        assert window.schedule_policy_combo.count() == 2
        assert window.log_text.toPlainText().count("===== Run") >= 2
    finally:
        window.close()


def test_09_close_while_running(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    window = MainWindow(service=_SlowService())
    try:
        window.generate_sample_data()
        window.start_run()
        event = QCloseEvent()
        monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.No)
        window.closeEvent(event)
        assert not event.isAccepted()

        event = QCloseEvent()
        monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
        window.closeEvent(event)
        assert window.cancellation_token is None or window.cancellation_token.is_cancelled()
    finally:
        if window.worker_thread is not None and window.worker_thread.isRunning():
            window.stop_run()
            _wait_for_thread(window)
        window.close()


def test_10_log_controls():
    window = MainWindow(service=SimulationService())
    try:
        window.append_log("[INFO] hello")
        assert "hello" in window.log_text.toPlainText()
        window.copy_log()
        assert "hello" in QApplication.clipboard().text()
        window.clear_log()
        assert window.log_text.toPlainText() == ""
    finally:
        window.close()


def test_11_20_flight_end_to_end_gui(monkeypatch, tmp_path):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(tmp_path))
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    window = MainWindow(service=SimulationService())
    try:
        window.n_flights_spin.setValue(20)
        window.noise_combo.setCurrentText("medium")
        window.generate_sample_data()
        window.start_run()
        _wait_for_thread(window, timeout_ms=90000)
        assert window.run_state == "completed"
        assert window.current_result is not None
        assert window.kpi_model.rowCount() == 4
        window.export_results()
        _wait_for_thread(window, "export_thread", timeout_ms=60000)
        assert (tmp_path / "export_manifest.json").exists()
    finally:
        window.close()


def test_12_monte_carlo_gui_integration(monkeypatch, tmp_path):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(tmp_path))
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    window = MainWindow(service=SimulationService())
    try:
        window.n_flights_spin.setValue(20)
        window.run_mode_combo.setCurrentText("monte_carlo")
        window.replications_spin.setValue(2)
        for profile, checkbox in window.noise_checks.items():
            checkbox.setChecked(profile in {"zero", "medium"})
        window.generate_sample_data()
        window.start_run()
        _wait_for_thread(window, timeout_ms=120000)
        assert window.run_state == "completed"
        assert len(window.reporting_tables.monte_carlo_summary) > 0
        assert len(window.reporting_tables.paired_summary) > 0
        assert window.comparison_chart_panel.canvas is not None
        window.export_results()
        _wait_for_thread(window, "export_thread", timeout_ms=60000)
        assert (tmp_path / "export_manifest.json").exists()
    finally:
        window.close()


def test_13_100_flight_rendering_regression(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
    window = MainWindow(service=SimulationService())
    try:
        window.n_flights_spin.setValue(100)
        window.noise_combo.setCurrentText("medium")
        for key, checkbox in window.policy_checks.items():
            checkbox.setChecked(key in {"fcfs", "cps3", "milp_one_shot", "milp_rolling"})
        window.generate_sample_data()
        window.start_run()
        _wait_for_thread(window, timeout_ms=120000)
        assert window.input_flights_model.rowCount() == 100
        assert window.gantt_panel.canvas is not None
        cps3_index = window.schedule_policy_combo.findData("cps3")
        window.schedule_policy_combo.setCurrentIndex(cps3_index)
        _app().processEvents()
        assert window.actual_model.rowCount() == 100
    finally:
        window.close()


def test_14_import_boundary():
    for rel_path in [
        "models/experiment_runner.py",
        "models/closed_loop.py",
        "models/reporting.py",
        "models/exporters.py",
        "services/simulation_service.py",
    ]:
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+PySide6\b", text, flags=re.MULTILINE)
    for rel_path in [
        "desktop/main_window.py",
        "desktop/workers.py",
        "desktop/table_model.py",
        "desktop/figure_panel.py",
    ]:
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert "streamlit" not in text.lower()
        assert "QThread.terminate" not in text
        assert ".terminate(" not in text
