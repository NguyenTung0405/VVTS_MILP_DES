"""
Phase 2E.1 acceptance tests: PySide6 desktop foundation, service and worker.
"""

from __future__ import annotations

import builtins
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QEventLoop, QThread, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from desktop.main_window import MainWindow
from desktop.workers import SimulationWorker
from services.simulation_service import (
    CancellationToken,
    SimulationCancelled,
    SimulationConfig,
    SimulationService,
)


def _app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _run_worker(worker: SimulationWorker, cancel_after_ms: int | None = None, timeout_ms: int = 5000):
    app = _app()
    thread = QThread()
    events = {"started": 0, "result": [], "error": [], "cancelled": [], "finished": 0, "logs": [], "progress": []}
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.started.connect(lambda: events.__setitem__("started", events["started"] + 1))
    worker.result.connect(lambda result: events["result"].append(result))
    worker.error.connect(lambda error: events["error"].append(error))
    worker.cancelled.connect(lambda partial: events["cancelled"].append(partial))
    worker.log.connect(lambda message: events["logs"].append(message))
    worker.progress.connect(lambda done, total, payload: events["progress"].append((done, total, payload)))
    worker.finished.connect(lambda: events.__setitem__("finished", events["finished"] + 1))
    worker.finished.connect(thread.quit)
    loop = QEventLoop()
    thread.finished.connect(loop.quit)
    if cancel_after_ms is not None:
        QTimer.singleShot(cancel_after_ms, worker.cancellation_token.cancel)
    QTimer.singleShot(timeout_ms, loop.quit)
    thread.start()
    loop.exec()
    if thread.isRunning():
        worker.cancel()
        thread.quit()
        thread.wait(3000)
    app.processEvents()
    return events


def test_01_simulation_config_validation():
    config = SimulationConfig.from_mapping({
        "dataset_mode": "sample",
        "n_flights": "20",
        "seed": "42",
        "policies": ["fcfs"],
        "noise_profiles": ["zero"],
        "rolling_step": "100",
        "freeze_horizon": "100",
        "lookahead_horizon": "500",
        "n_replications": "1",
        "run_mode": "single_experiment",
    }).validate()
    assert config.n_flights == 20
    assert config.seed == 42

    for bad in [
        {"rolling_step": 0},
        {"freeze_horizon": -1},
        {"lookahead_horizon": 50, "freeze_horizon": 100},
    ]:
        values = config.__dict__.copy()
        values.update(bad)
        try:
            SimulationConfig(**values).validate()
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid config accepted: {bad}")


def test_02_simulation_service_single_experiment_no_print(monkeypatch):
    service = SimulationService()
    flights = service.generate_sample_data(20, seed=1)
    logs = []
    progress = []

    def fail_print(*args, **kwargs):
        raise AssertionError("print should not be service output")

    monkeypatch.setattr(builtins, "print", fail_print)
    result = service.run_single_experiment(
        flights,
        ["fcfs"],
        "zero",
        1,
        SimulationConfig().rolling_config(),
        log_callback=logs.append,
        progress_callback=lambda done, total, payload: progress.append((done, total, payload)),
    )

    assert result.policy_results["fcfs"].success
    assert logs
    assert progress


class _MockSuccessService:
    def run_from_config(self, config, progress_callback=None, log_callback=None, cancel_check=None):
        log_callback("[INFO] mock") if log_callback else None
        progress_callback(1, 1, {"ok": True}) if progress_callback else None
        return {"ok": True}


class _MockErrorService:
    def run_from_config(self, config, progress_callback=None, log_callback=None, cancel_check=None):
        raise RuntimeError("mock failure")


class _MockCancelService:
    def run_from_config(self, config, progress_callback=None, log_callback=None, cancel_check=None):
        for idx in range(20):
            if cancel_check and cancel_check():
                raise SimulationCancelled("cancelled", partial_result={"done": idx})
            progress_callback(idx, 20, {}) if progress_callback else None
            time.sleep(0.01)
        return {"done": 20}


def test_03_worker_success():
    worker = SimulationWorker(_MockSuccessService(), SimulationConfig(policies=["fcfs"]))
    events = _run_worker(worker)

    assert events["started"] == 1
    assert events["result"] == [{"ok": True}]
    assert events["finished"] == 1
    assert events["error"] == []


def test_04_worker_error():
    worker = SimulationWorker(_MockErrorService(), SimulationConfig(policies=["fcfs"]))
    events = _run_worker(worker)

    assert events["error"]
    assert events["finished"] == 1
    assert events["result"] == []


def test_05_worker_cancellation():
    worker = SimulationWorker(_MockCancelService(), SimulationConfig(policies=["fcfs"]))
    events = _run_worker(worker, cancel_after_ms=30)

    assert events["cancelled"]
    assert events["finished"] == 1
    assert events["result"] == []


def test_06_main_window_creation():
    _app()
    window = MainWindow(service=_MockSuccessService())
    try:
        assert window.tabs.count() == 7
        assert window.run_button.text() == "Chạy"
        assert window.stop_button.text() == "Dừng"
        assert window.export_button.text() == "Xuất kết quả"
        assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == [
            "Cấu hình",
            "Dữ liệu",
            "Lịch điều phối",
            "Rolling horizon",
            "KPI",
            "So sánh chính sách",
            "Nhật ký",
        ]
        assert window.current_result is None
    finally:
        window.close()


def test_07_run_button_state():
    _app()
    window = MainWindow(service=_MockSuccessService())
    try:
        window._set_running(True)
        assert not window.run_button.isEnabled()
        assert window.stop_button.isEnabled()
        assert not window.n_flights_spin.isEnabled()
        window._set_running(False)
        assert window.run_button.isEnabled()
        assert not window.stop_button.isEnabled()
    finally:
        window.close()


def test_08_result_retained_and_export_enabled():
    _app()
    window = MainWindow(service=_MockSuccessService())
    try:
        window.on_result({"result": True})
        assert window.current_result == {"result": True}
        assert window.export_button.isEnabled()
    finally:
        window.close()


def test_09_log_displayed():
    _app()
    window = MainWindow(service=_MockSuccessService())
    try:
        window.append_log("[INFO] Xin chao")
        assert "Xin chao" in window.log_text.toPlainText()
    finally:
        window.close()


def test_10_export_action(monkeypatch, tmp_path):
    class ExportService(_MockSuccessService):
        def __init__(self):
            self.calls = []

        def export_results(self, result, output_dir, options):
            self.calls.append((result, Path(output_dir), options))
            return type("Manifest", (), {"success": True, "created_files": ["a", "b"], "failed_files": []})()

    service = ExportService()
    _app()
    window = MainWindow(service=service)
    window.current_result = {"ok": True}
    try:
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(tmp_path))
        monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)
        monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: None)
        window.export_results()
        loop = QEventLoop()
        if window.export_thread is not None:
            window.export_thread.finished.connect(loop.quit)
        QTimer.singleShot(5000, loop.quit)
        loop.exec()
        _app().processEvents()
        assert service.calls
        assert service.calls[0][1] == tmp_path
        assert not any(ROOT.samefile(parent) for parent in [tmp_path])
    finally:
        window.close()


def test_11_20_flight_gui_service_integration():
    app = _app()
    window = MainWindow()
    try:
        window.n_flights_spin.setValue(20)
        window.noise_combo.setCurrentText("medium")
        window.seed_spin.setValue(321)
        window.generate_sample_data()
        window.start_run()
        loop = QEventLoop()
        if window.worker_thread is not None:
            window.worker_thread.finished.connect(loop.quit)
        QTimer.singleShot(20000, loop.quit)
        loop.exec()
        app.processEvents()

        assert window.current_result is not None
        assert window.export_button.isEnabled()
        assert window.progress_bar.value() == 100
        assert "Hoàn thành" in window.log_text.toPlainText()
    finally:
        window.close()


def test_12_import_boundary():
    for rel_path in [
        "models/experiment_runner.py",
        "models/closed_loop.py",
        "models/reporting.py",
        "models/exporters.py",
        "services/simulation_service.py",
    ]:
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+PySide6\b", text, flags=re.MULTILINE)
        assert not re.search(r"^\s*(from|import)\s+streamlit\b", text, flags=re.MULTILINE | re.IGNORECASE)
        assert "st.session_state" not in text
