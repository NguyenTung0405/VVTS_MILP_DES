"""Phase 2E.2 acceptance tests for PySide6 result rendering."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from matplotlib.figure import Figure
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication

from desktop.figure_panel import FigurePanel
from desktop.main_window import KPI_METRICS, MainWindow
from desktop.table_model import DataFrameTableModel
from services.simulation_service import SimulationConfig, SimulationService


@pytest.fixture(scope="session")
def app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(scope="session")
def service():
    return SimulationService()


@pytest.fixture(scope="session")
def single_result(service):
    flights = service.generate_sample_data(20, seed=11)
    return service.run_single_experiment(
        flights,
        ["fcfs", "cps3", "milp_one_shot", "milp_rolling"],
        "medium",
        11,
        SimulationConfig().rolling_config(),
    )


@pytest.fixture(scope="session")
def hundred_result(service):
    flights = service.generate_sample_data(100, seed=12)
    return service.run_single_experiment(
        flights,
        ["fcfs", "cps3"],
        "zero",
        12,
        SimulationConfig().rolling_config(),
    )


@pytest.fixture(scope="session")
def monte_carlo_result(service):
    flights = service.generate_sample_data(8, seed=13)
    return service.run_monte_carlo(
        flights,
        ["fcfs", "cps3", "milp_one_shot", "milp_rolling"],
        ["zero", "low"],
        seeds=(13,),
        rolling_config=SimulationConfig().rolling_config(),
    )


def test_01_dataframe_table_model(app):
    source = pd.DataFrame({"a": [1.23456, np.nan], "b": ["x", "y"]}, index=[10, 11])
    model = DataFrameTableModel(source)

    assert model.rowCount() == 2
    assert model.columnCount() == 2
    assert model.headerData(0, Qt.Horizontal) == "a"
    assert model.headerData(1, Qt.Vertical) == "2"
    assert model.data(model.index(0, 0)) == "1.235"
    assert model.data(model.index(1, 0)) == ""
    assert source.iloc[0, 0] == 1.23456

    model.set_dataframe(pd.DataFrame({"c": [5]}))
    assert model.columnCount() == 1
    assert model.headerData(0, Qt.Horizontal) == "c"

    model.set_dataframe(pd.DataFrame())
    assert model.rowCount() == 0
    assert model.columnCount() == 0


def test_02_figure_panel(app, monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("plt.show called")))
    panel = FigurePanel()
    try:
        panel.set_figure(Figure())
        assert panel.canvas is not None
        first_canvas = panel.canvas
        panel.set_figure(Figure())
        assert panel.canvas is not None
        assert panel.canvas is not first_canvas
        panel.clear()
        assert panel.canvas is None
        assert not panel.placeholder_label.isHidden()
        assert "Chưa có" in panel.placeholder_label.text()
    finally:
        panel.close()


def test_03_empty_state_main_window(app):
    window = MainWindow(service=SimulationService())
    try:
        assert window.tabs.count() == 7
        assert window.current_result is None
        assert window.input_flights_model.rowCount() == 0
        assert not window.schedule_policy_combo.isEnabled()
        assert "Chưa có" in window.gantt_panel.placeholder_label.text()
    finally:
        window.close()


def test_04_display_single_experiment_result(app, single_result):
    window = MainWindow(service=SimulationService())
    try:
        window.display_result(single_result)
        assert window.input_flights_model.rowCount() == 20
        assert window.schedule_policy_combo.count() == 4
        assert window.planned_model.rowCount() > 0
        assert window.actual_model.rowCount() > 0
        assert window.kpi_model.rowCount() == 4
        assert window.gantt_panel.canvas is not None
    finally:
        window.close()


def test_05_policy_switching(app, single_result):
    window = MainWindow(service=SimulationService())
    try:
        window.display_result(single_result)
        seen_first_ids = {}
        for policy in ["fcfs", "cps3", "milp_one_shot", "milp_rolling"]:
            index = window.schedule_policy_combo.findData(policy)
            assert index >= 0
            window.schedule_policy_combo.setCurrentIndex(index)
            app.processEvents()
            assert window.actual_model.rowCount() == 20
            seen_first_ids[policy] = window.actual_model.data(window.actual_model.index(0, 0))
            assert window.gantt_panel.canvas is not None
        assert set(seen_first_ids) == {"fcfs", "cps3", "milp_one_shot", "milp_rolling"}
    finally:
        window.close()


def test_06_rolling_tab(app, single_result):
    window = MainWindow(service=SimulationService())
    try:
        window.display_result(single_result)
        rolling_index = window.schedule_policy_combo.findData("milp_rolling")
        window.schedule_policy_combo.setCurrentIndex(rolling_index)
        app.processEvents()
        assert window.epoch_model.rowCount() > 0
        assert "boundary_before" in window.epoch_detail_text.toPlainText()
        assert window.rolling_timeline_panel.canvas is not None

        fcfs_index = window.schedule_policy_combo.findData("fcfs")
        window.schedule_policy_combo.setCurrentIndex(fcfs_index)
        app.processEvents()
        assert window.epoch_model.rowCount() > 0
        assert "Rolling horizon" in window.rolling_status_label.text()
    finally:
        window.close()


def test_07_kpi_metric_switching(app, single_result):
    window = MainWindow(service=SimulationService())
    try:
        window.display_result(single_result)
        for metric in KPI_METRICS:
            index = window.kpi_metric_combo.findText(metric)
            assert index >= 0
            window.kpi_metric_combo.setCurrentIndex(index)
            app.processEvents()
            assert window.kpi_chart_panel.canvas is not None or "Không có" in window.kpi_chart_panel.placeholder_label.text()
        window.kpi_metric_combo.setCurrentText("metric_khong_hop_le")
        window.refresh_kpi_tab()
        assert window.kpi_model.rowCount() == 4
    finally:
        window.close()


def test_08_monte_carlo_comparison(app, monte_carlo_result):
    window = MainWindow(service=SimulationService())
    try:
        window.display_result(monte_carlo_result)
        assert window.comparison_model.rowCount() > 0
        assert window.comparison_noise_combo.count() >= 2
        for chart_type in ["Phân phối", "Mean + CI95", "Chênh lệch so với FCFS"]:
            window.comparison_chart_combo.setCurrentText(chart_type)
            app.processEvents()
            assert window.comparison_chart_panel.canvas is not None
    finally:
        window.close()


def test_09_result_replacement(app, single_result, hundred_result):
    window = MainWindow(service=SimulationService())
    try:
        window.display_result(single_result)
        assert window.input_flights_model.rowCount() == 20
        old_canvas = window.gantt_panel.canvas
        window.display_result(hundred_result)
        assert window.input_flights_model.rowCount() == 100
        assert window.schedule_policy_combo.count() == 2
        assert window.schedule_policy_combo.findData("milp_rolling") == -1
        assert window.gantt_panel.canvas is not None
        assert window.gantt_panel.canvas is not old_canvas
    finally:
        window.close()


def test_10_rendering_failure_isolated(app, single_result, monkeypatch):
    from desktop import main_window

    window = MainWindow(service=SimulationService())
    try:
        window.display_result(single_result)

        def fail_plot(*args, **kwargs):
            raise RuntimeError("plot failed")

        monkeypatch.setattr(main_window.plotting, "plot_schedule_gantt", fail_plot)
        window.refresh_schedule_tab()
        assert "Lỗi render Gantt" in window.gantt_panel.placeholder_label.text()
        assert "plot failed" in window.log_text.toPlainText()
        assert window.kpi_model.rowCount() == 4
    finally:
        window.close()


def test_11_20_flight_ui_integration(app):
    window = MainWindow()
    try:
        window.n_flights_spin.setValue(20)
        window.noise_combo.setCurrentText("medium")
        window.seed_spin.setValue(21)
        window.generate_sample_data()
        window.start_run()
        loop = QEventLoop()
        if window.worker_thread is not None:
            window.worker_thread.finished.connect(loop.quit)
        QTimer.singleShot(30000, loop.quit)
        loop.exec()
        app.processEvents()

        assert window.current_result is not None
        assert window.input_flights_model.rowCount() == 20
        assert window.schedule_policy_combo.count() == 4
        assert window.kpi_chart_panel.canvas is not None
        rolling_index = window.schedule_policy_combo.findData("milp_rolling")
        window.schedule_policy_combo.setCurrentIndex(rolling_index)
        app.processEvents()
        assert window.epoch_model.rowCount() > 0
    finally:
        window.close()


def test_12_100_flight_rendering(app, hundred_result):
    window = MainWindow(service=SimulationService())
    try:
        window.display_result(hundred_result)
        assert window.input_flights_model.rowCount() == 100
        assert window.gantt_panel.canvas is not None
        cps3_index = window.schedule_policy_combo.findData("cps3")
        window.schedule_policy_combo.setCurrentIndex(cps3_index)
        app.processEvents()
        assert window.actual_model.rowCount() == 100
        assert window.gantt_panel.canvas is not None
    finally:
        window.close()


def test_13_import_boundary():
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
    for rel_path in [
        "desktop/main_window.py",
        "desktop/table_model.py",
        "desktop/figure_panel.py",
    ]:
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+streamlit\b", text, flags=re.MULTILINE | re.IGNORECASE)
