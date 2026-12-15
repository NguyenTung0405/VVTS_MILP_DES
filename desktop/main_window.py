"""Phase 2E PySide6 MainWindow for displaying structured simulation results."""

from __future__ import annotations

import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd
from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSplitter,
    QSpinBox,
    QTabWidget,
    QTableView,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from desktop.figure_panel import FigurePanel
from desktop.table_model import DataFrameTableModel
from desktop.workers import ExportWorker, SimulationWorker
from models import plotting
from models.reporting import ReportingTables, build_reporting_tables, empty_table, serialize_table
from models.scenario_generator import available_scenarios
from services.simulation_service import CancellationToken, SimulationConfig, SimulationService


POLICY_LABELS = {
    "fcfs": "FCFS",
    "cps3": "CPS-3",
    "milp_one_shot": "MILP one-shot",
    "milp_rolling": "MILP rolling",
}

KPI_METRICS = [
    "total_delay",
    "mean_delay",
    "p95_delay",
    "max_delay",
    "throughput",
    "runway_utilization",
    "solve_time",
    "n_reschedules",
    "violation_count",
]

MC_CHART_TYPES = [
    "Phân phối",
    "Mean + CI95",
    "Chênh lệch so với FCFS",
]


class MainWindow(QMainWindow):
    def __init__(self, service: SimulationService | None = None) -> None:
        super().__init__()
        self.service = service or SimulationService()
        self.current_result = None
        self.reporting_tables: ReportingTables | None = None
        self.current_config: SimulationConfig | None = None
        self.current_input_flights: pd.DataFrame | None = None
        self.current_scenario_metadata: dict | None = None
        self.current_input_source: str | None = None
        self.worker: SimulationWorker | None = None
        self.worker_thread: QThread | None = None
        self.export_worker: ExportWorker | None = None
        self.export_thread: QThread | None = None
        self.cancellation_token: CancellationToken | None = None
        self.run_state = "idle"
        self._last_progress_value = 0

        self.setWindowTitle("VVTS MILP-DES")
        self.resize(1180, 780)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self._build_config_tab()
        self._build_data_tab()
        self._build_schedule_tab()
        self._build_rolling_tab()
        self._build_kpi_tab()
        self._build_comparison_tab()
        self._build_log_tab()
        self.statusBar().showMessage("Sẵn sàng")
        self._show_empty_state()
        self.set_run_state("idle")

    def _build_config_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        form_group = QGroupBox("Cấu hình mô phỏng")
        form = QFormLayout(form_group)

        self.dataset_mode_combo = QComboBox()
        self.dataset_mode_combo.addItem("Kịch bản có sẵn", "scenario")
        self.dataset_mode_combo.addItem("File CSV/Excel", "file")
        self.dataset_mode_combo.currentIndexChanged.connect(self._on_dataset_mode_changed)
        self.scenario_combo = QComboBox()
        self._scenarios = available_scenarios()
        for scenario_id, spec in self._scenarios.items():
            self.scenario_combo.addItem(spec["name"], scenario_id)
        self.scenario_combo.currentIndexChanged.connect(self._on_scenario_changed)
        self.scenario_description_label = QLabel("")
        self.scenario_description_label.setWordWrap(True)
        self.input_file_label = QLabel("(chưa chọn file)")
        self.choose_file_button = QPushButton("Chọn file")
        self.choose_file_button.clicked.connect(self._choose_input_file)
        self.generate_data_button = QPushButton("Sinh dữ liệu")
        self.generate_data_button.clicked.connect(self.generate_sample_data)
        self.save_data_button = QPushButton("Lưu dữ liệu CSV")
        self.save_data_button.clicked.connect(self.save_input_data_csv)
        file_row = QHBoxLayout()
        file_row.addWidget(self.input_file_label, 1)
        file_row.addWidget(self.choose_file_button)
        file_row.addWidget(self.generate_data_button)
        file_row.addWidget(self.save_data_button)

        self.n_flights_spin = QSpinBox()
        self.n_flights_spin.setRange(1, 500)
        self.n_flights_spin.setValue(20)
        self.n_flights_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)

        self.policy_checks = {}
        policy_row = QHBoxLayout()
        for label, key in [
            ("FCFS", "fcfs"),
            ("CPS-3", "cps3"),
            ("MILP one-shot", "milp_one_shot"),
            ("MILP rolling", "milp_rolling"),
        ]:
            checkbox = QCheckBox(label)
            checkbox.setChecked(True)
            self.policy_checks[key] = checkbox
            policy_row.addWidget(checkbox)

        self.noise_combo = QComboBox()
        self.noise_combo.addItems(["zero", "low", "medium", "high"])
        self.noise_combo.setCurrentText("medium")
        self.noise_checks = {}
        noise_row = QHBoxLayout()
        for profile in ["zero", "low", "medium", "high"]:
            checkbox = QCheckBox(profile)
            checkbox.setChecked(profile == "medium")
            self.noise_checks[profile] = checkbox
            noise_row.addWidget(checkbox)

        self.dataset_seed_spin = QSpinBox()
        self.dataset_seed_spin.setRange(0, 999999)
        self.dataset_seed_spin.setValue(100)
        self.noise_seed_spin = QSpinBox()
        self.noise_seed_spin.setRange(0, 999999)
        self.noise_seed_spin.setValue(100)
        self.base_noise_seed_spin = QSpinBox()
        self.base_noise_seed_spin.setRange(0, 999999)
        self.base_noise_seed_spin.setValue(100)
        self.seed_spin = self.dataset_seed_spin

        self.rolling_step_spin = QDoubleSpinBox()
        self.rolling_step_spin.setRange(1.0, 10000.0)
        self.rolling_step_spin.setValue(100.0)
        self.rolling_step_spin.setSuffix(" s")
        self.rolling_step_spin.setToolTip("Số giây giữa hai lần cập nhật rolling horizon.")

        self.freeze_horizon_spin = QDoubleSpinBox()
        self.freeze_horizon_spin.setRange(0.0, 10000.0)
        self.freeze_horizon_spin.setValue(100.0)
        self.freeze_horizon_spin.setSuffix(" s")
        self.freeze_horizon_spin.setToolTip("Số giây gần hiện tại được giữ cam kết, không tái tối ưu planned time.")

        self.lookahead_horizon_spin = QDoubleSpinBox()
        self.lookahead_horizon_spin.setRange(1.0, 10000.0)
        self.lookahead_horizon_spin.setValue(500.0)
        self.lookahead_horizon_spin.setSuffix(" s")
        self.lookahead_horizon_spin.setToolTip("Số giây tương lai được đưa vào MILP tại mỗi epoch.")

        self.replications_spin = QSpinBox()
        self.replications_spin.setRange(1, 1000)
        self.replications_spin.setValue(1)

        self.run_mode_combo = QComboBox()
        self.run_mode_combo.addItems(["single_experiment", "monte_carlo"])
        self.run_mode_combo.setCurrentText("single_experiment")

        form.addRow("Nguồn dữ liệu", self.dataset_mode_combo)
        form.addRow("Kịch bản", self.scenario_combo)
        form.addRow("Mô tả kịch bản", self.scenario_description_label)
        form.addRow("File dữ liệu", file_row)
        form.addRow("Số chuyến mẫu", self.n_flights_spin)
        form.addRow("Chính sách", policy_row)
        form.addRow("Noise profile", self.noise_combo)
        form.addRow("Noise profiles Monte Carlo", noise_row)
        form.addRow("Dataset seed", self.dataset_seed_spin)
        form.addRow("Noise seed", self.noise_seed_spin)
        form.addRow("Base noise seed Monte Carlo", self.base_noise_seed_spin)
        form.addRow("Rolling step (giây)", self.rolling_step_spin)
        form.addRow("Freeze horizon (giây)", self.freeze_horizon_spin)
        form.addRow("Lookahead horizon (giây)", self.lookahead_horizon_spin)
        form.addRow("Số replication", self.replications_spin)
        form.addRow("Chế độ chạy", self.run_mode_combo)

        buttons = QHBoxLayout()
        self.run_button = QPushButton("Chạy")
        self.stop_button = QPushButton("Dừng")
        self.export_button = QPushButton("Xuất kết quả")
        self.stop_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.run_button.clicked.connect(self.start_run)
        self.stop_button.clicked.connect(self.stop_run)
        self.export_button.clicked.connect(self.export_results)
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.export_button)
        buttons.addStretch(1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.status_label = QLabel("Sẵn sàng")

        layout.addWidget(form_group)
        layout.addLayout(buttons)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)
        layout.addStretch(1)
        self.tabs.addTab(tab, "Cấu hình")

        self.config_controls = [
            self.dataset_mode_combo,
            self.scenario_combo,
            self.choose_file_button,
            self.generate_data_button,
            self.save_data_button,
            self.n_flights_spin,
            self.noise_combo,
            *self.noise_checks.values(),
            self.dataset_seed_spin,
            self.noise_seed_spin,
            self.base_noise_seed_spin,
            self.rolling_step_spin,
            self.freeze_horizon_spin,
            self.lookahead_horizon_spin,
            self.replications_spin,
            self.run_mode_combo,
            *self.policy_checks.values(),
        ]
        self._on_scenario_changed()
        self._on_dataset_mode_changed()

    def _build_data_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.data_status_label = QLabel("Chưa có dữ liệu chuyến bay")
        self.data_summary_label = QLabel("")
        self.data_summary_label.setWordWrap(True)
        self.input_flights_model = DataFrameTableModel()
        self.input_flights_table = self._table_view(self.input_flights_model)
        layout.addWidget(self.data_status_label)
        layout.addWidget(self.data_summary_label)
        layout.addWidget(self.input_flights_table, 1)
        self.tabs.addTab(tab, "Dữ liệu")

    def _build_schedule_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        selector = QHBoxLayout()
        selector.addWidget(QLabel("Chính sách"))
        self.schedule_policy_combo = QComboBox()
        self.schedule_policy_combo.currentIndexChanged.connect(self.refresh_schedule_tab)
        self.schedule_policy_combo.currentIndexChanged.connect(self.refresh_rolling_tab)
        self.schedule_policy_combo.currentIndexChanged.connect(self.refresh_kpi_tab)
        selector.addWidget(self.schedule_policy_combo)
        selector.addStretch(1)

        splitter = QSplitter(Qt.Vertical)
        tables = QWidget()
        table_layout = QGridLayout(tables)
        self.planned_model = DataFrameTableModel()
        self.actual_model = DataFrameTableModel()
        self.planned_table = self._table_view(self.planned_model)
        self.actual_table = self._table_view(self.actual_model)
        table_layout.addWidget(QLabel("Lịch kế hoạch"), 0, 0)
        table_layout.addWidget(QLabel("Lịch thực tế"), 0, 1)
        table_layout.addWidget(self.planned_table, 1, 0)
        table_layout.addWidget(self.actual_table, 1, 1)

        self.gantt_panel = FigurePanel("Chưa có lịch điều phối")
        splitter.addWidget(tables)
        splitter.addWidget(self.gantt_panel)
        splitter.setSizes([320, 360])
        layout.addLayout(selector)
        layout.addWidget(splitter, 1)
        self.tabs.addTab(tab, "Lịch điều phối")

    def _build_rolling_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.rolling_status_label = QLabel("Dữ liệu rolling horizon chỉ áp dụng cho MILP rolling.")
        self.epoch_model = DataFrameTableModel()
        self.epoch_table = self._table_view(self.epoch_model)
        self.epoch_table.clicked.connect(self._on_epoch_selected)
        self.epoch_detail_text = QTextEdit()
        self.epoch_detail_text.setReadOnly(True)
        self.rolling_timeline_panel = FigurePanel("Chưa có dữ liệu rolling horizon")

        splitter = QSplitter(Qt.Vertical)
        top = QWidget()
        top_layout = QGridLayout(top)
        top_layout.addWidget(self.rolling_status_label, 0, 0, 1, 2)
        top_layout.addWidget(self.epoch_table, 1, 0)
        top_layout.addWidget(self.epoch_detail_text, 1, 1)
        splitter.addWidget(top)
        splitter.addWidget(self.rolling_timeline_panel)
        splitter.setSizes([360, 320])
        layout.addWidget(splitter, 1)
        self.tabs.addTab(tab, "Rolling horizon")

    def _build_kpi_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Metric"))
        self.kpi_metric_combo = QComboBox()
        self.kpi_metric_combo.addItems(KPI_METRICS)
        self.kpi_metric_combo.currentIndexChanged.connect(self.refresh_kpi_tab)
        controls.addWidget(self.kpi_metric_combo)
        controls.addStretch(1)

        self.kpi_summary_label = QLabel("Chưa có KPI")
        self.kpi_model = DataFrameTableModel()
        self.kpi_table = self._table_view(self.kpi_model)
        self.kpi_chart_panel = FigurePanel("Chưa có biểu đồ KPI")
        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self.kpi_table)
        splitter.addWidget(self.kpi_chart_panel)
        splitter.setSizes([260, 360])
        layout.addLayout(controls)
        layout.addWidget(self.kpi_summary_label)
        layout.addWidget(splitter, 1)
        self.tabs.addTab(tab, "KPI")

    def _build_comparison_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Noise profile"))
        self.comparison_noise_combo = QComboBox()
        self.comparison_noise_combo.currentIndexChanged.connect(self.refresh_comparison_tab)
        controls.addWidget(self.comparison_noise_combo)
        controls.addWidget(QLabel("Metric"))
        self.comparison_metric_combo = QComboBox()
        self.comparison_metric_combo.addItems(KPI_METRICS)
        self.comparison_metric_combo.currentIndexChanged.connect(self.refresh_comparison_tab)
        controls.addWidget(self.comparison_metric_combo)
        controls.addWidget(QLabel("Biểu đồ"))
        self.comparison_chart_combo = QComboBox()
        self.comparison_chart_combo.addItems(MC_CHART_TYPES)
        self.comparison_chart_combo.currentIndexChanged.connect(self.refresh_comparison_tab)
        controls.addWidget(self.comparison_chart_combo)
        controls.addStretch(1)

        self.comparison_status_label = QLabel("Chưa có dữ liệu so sánh")
        self.comparison_model = DataFrameTableModel()
        self.comparison_table = self._table_view(self.comparison_model)
        self.comparison_chart_panel = FigurePanel("Chưa có biểu đồ so sánh")
        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self.comparison_table)
        splitter.addWidget(self.comparison_chart_panel)
        splitter.setSizes([260, 360])
        layout.addLayout(controls)
        layout.addWidget(self.comparison_status_label)
        layout.addWidget(splitter, 1)
        self.tabs.addTab(tab, "So sánh chính sách")

    def _build_log_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        buttons = QHBoxLayout()
        clear_button = QPushButton("Xóa nhật ký")
        copy_button = QPushButton("Sao chép")
        clear_button.clicked.connect(self.clear_log)
        copy_button.clicked.connect(self.copy_log)
        buttons.addWidget(clear_button)
        buttons.addWidget(copy_button)
        buttons.addStretch(1)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        layout.addLayout(buttons)
        layout.addWidget(self.log_text)
        self.tabs.addTab(tab, "Nhật ký")

    def _table_view(self, model: DataFrameTableModel) -> QTableView:
        view = QTableView()
        view.setModel(model)
        view.setSortingEnabled(False)
        view.setAlternatingRowColors(True)
        view.setSelectionBehavior(QTableView.SelectRows)
        view.setWordWrap(False)
        return view

    def _show_empty_state(self) -> None:
        self.input_flights_model.set_dataframe(empty_table("input_flights"))
        if hasattr(self, "data_summary_label"):
            self.data_summary_label.setText("")
        self.planned_model.set_dataframe(empty_table("planned_schedules"))
        self.actual_model.set_dataframe(empty_table("actual_schedules"))
        self.epoch_model.set_dataframe(empty_table("epoch_log"))
        self.kpi_model.set_dataframe(empty_table("policy_metrics"))
        self.comparison_model.set_dataframe(pd.DataFrame())
        self.gantt_panel.clear("Chưa có lịch điều phối")
        self.rolling_timeline_panel.clear("Dữ liệu rolling horizon chỉ áp dụng cho MILP rolling.")
        self.kpi_chart_panel.clear("Chưa có biểu đồ KPI")
        self.comparison_chart_panel.clear("Chưa có biểu đồ so sánh")
        self.schedule_policy_combo.setEnabled(False)
        self.kpi_metric_combo.setEnabled(False)
        self.comparison_noise_combo.setEnabled(False)
        self.comparison_metric_combo.setEnabled(False)
        self.comparison_chart_combo.setEnabled(False)

    def _choose_input_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file dữ liệu",
            "",
            "Data files (*.csv *.xlsx *.xls);;All files (*)",
        )
        if path:
            self.load_input_file(Path(path))

    def _on_dataset_mode_changed(self) -> None:
        mode = self.dataset_mode_combo.currentData() or self.dataset_mode_combo.currentText()
        scenario_mode = mode in {"scenario", "sample", "Kịch bản có sẵn"}
        self.scenario_combo.setEnabled(scenario_mode)
        self.generate_data_button.setEnabled(scenario_mode)
        self.choose_file_button.setEnabled(not scenario_mode)
        if scenario_mode:
            self.input_file_label.setText("(dữ liệu kịch bản)")

    def _on_scenario_changed(self) -> None:
        scenario_id = str(self.scenario_combo.currentData() or "baseline_sparse")
        spec = self._scenarios.get(scenario_id, {})
        self.scenario_description_label.setText(
            " | ".join([
                f"Mục đích: {spec.get('purpose', '')}",
                f"Đặc điểm: {spec.get('characteristics', '')}",
                f"So sánh policy: {spec.get('comparison_guidance', '')}",
            ])
        )
        witness = scenario_id == "optimization_witness"
        if witness:
            self.n_flights_spin.setValue(5)
        self.n_flights_spin.setEnabled(not witness)
        self.dataset_seed_spin.setEnabled(not witness)

    def save_input_data_csv(self) -> None:
        if self.current_input_flights is None or len(self.current_input_flights) == 0:
            self._show_user_error("Lỗi dữ liệu đầu vào", "Chưa có dữ liệu để lưu.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu dữ liệu CSV",
            "input_dataset.csv",
            "CSV files (*.csv);;All files (*)",
        )
        if not path:
            return
        try:
            self.current_input_flights.to_csv(path, index=False, encoding="utf-8-sig")
        except Exception as exc:
            self._show_user_error("Lỗi xuất dữ liệu", f"Không lưu được CSV: {exc}")
            return
        self.append_log(f"[INFO] Đã lưu dữ liệu CSV: {path}")

    def generate_sample_data(self) -> None:
        try:
            scenario_id = str(self.scenario_combo.currentData() or "baseline_sparse")
            n_flights = int(self.n_flights_spin.value())
            dataset_seed = None if scenario_id == "optimization_witness" else int(self.dataset_seed_spin.value())
            dataset = self.service.generate_scenario_data(scenario_id, n_flights, dataset_seed)
            flights = dataset.flights
        except Exception as exc:
            self._show_user_error("Lỗi dữ liệu đầu vào", f"Không sinh được dữ liệu mẫu: {exc}")
            return
        self.current_input_flights = flights.copy().reset_index(drop=True)
        self.current_scenario_metadata = dict(getattr(flights, "attrs", {}).get("scenario_metadata") or dataset.metadata.to_dict())
        self.current_input_source = f"scenario:{scenario_id}:{n_flights}:dataset_seed={dataset_seed}"
        self.dataset_mode_combo.setCurrentIndex(max(0, self.dataset_mode_combo.findData("scenario")))
        self.input_file_label.setText("(dữ liệu kịch bản)")
        self.input_flights_model.set_dataframe(self._display_input_flights(self.current_input_flights))
        self._update_data_summary(self.current_input_flights)
        fingerprint = (self.current_scenario_metadata or {}).get("dataset_fingerprint", "")
        self.append_log(
            f"[INFO] Đã sinh dữ liệu kịch bản: {scenario_id}, "
            f"{len(self.current_input_flights)} chuyến, dataset_seed={dataset_seed}, "
            f"fingerprint={str(fingerprint)[:12]}"
        )

    def load_input_file(self, path: Path) -> None:
        try:
            flights = self.service.load_input_data(path)
        except Exception as exc:
            self._show_user_error("Lỗi dữ liệu đầu vào", f"File dữ liệu không hợp lệ: {exc}")
            return
        self.current_input_flights = flights.copy().reset_index(drop=True)
        self.current_scenario_metadata = dict(getattr(flights, "attrs", {}).get("scenario_metadata") or {})
        self.current_input_source = str(path)
        self.dataset_mode_combo.setCurrentIndex(max(0, self.dataset_mode_combo.findData("file")))
        self.input_file_label.setText(str(path))
        self.input_flights_model.set_dataframe(self._display_input_flights(self.current_input_flights))
        self._update_data_summary(self.current_input_flights)
        self.append_log(f"[INFO] Đã nạp file dữ liệu: {path}")

    def build_config(self) -> SimulationConfig:
        policies = [
            key for key, checkbox in self.policy_checks.items()
            if checkbox.isChecked()
        ]
        noise_profiles = [profile for profile, checkbox in self.noise_checks.items() if checkbox.isChecked()]
        if self.run_mode_combo.currentText() != "monte_carlo":
            noise_profiles = [self.noise_combo.currentText()]
        input_file = self.input_file_label.text()
        if input_file.startswith("("):
            input_file = None
        dataset_mode = str(self.dataset_mode_combo.currentData() or self.dataset_mode_combo.currentText())
        scenario_id = str(self.scenario_combo.currentData() or "baseline_sparse")
        return SimulationConfig(
            dataset_mode=dataset_mode,
            scenario_id=scenario_id,
            input_file=input_file,
            n_flights=self.n_flights_spin.value(),
            policies=policies,
            noise_profiles=noise_profiles,
            seed=self.noise_seed_spin.value(),
            dataset_seed=None if scenario_id == "optimization_witness" else self.dataset_seed_spin.value(),
            noise_seed=self.noise_seed_spin.value(),
            base_noise_seed=self.base_noise_seed_spin.value(),
            n_replications=self.replications_spin.value(),
            rolling_step=self.rolling_step_spin.value(),
            freeze_horizon=self.freeze_horizon_spin.value(),
            lookahead_horizon=self.lookahead_horizon_spin.value(),
            run_mode=self.run_mode_combo.currentText(),
        ).validate()

    def update_input_preview(self) -> None:
        if self.current_input_flights is None:
            self.input_flights_model.set_dataframe(empty_table("input_flights"))
            self.data_status_label.setText("Chưa có dữ liệu chuyến bay")
            self.data_summary_label.setText("")
            return
        self.input_flights_model.set_dataframe(self._display_input_flights(self.current_input_flights))
        self._update_data_summary(self.current_input_flights)

    def _update_data_summary(self, flights: pd.DataFrame) -> None:
        metadata = dict(getattr(flights, "attrs", {}).get("scenario_metadata") or self.current_scenario_metadata or {})
        self.current_scenario_metadata = metadata
        self.data_status_label.setText(f"Dữ liệu chuyến bay: {len(flights)} chuyến")
        if not metadata:
            self.data_summary_label.setText("")
            return
        congestion = metadata.get("congestion_indicator") or {}
        fingerprint = str(metadata.get("dataset_fingerprint") or "")
        rows = [
            f"Kịch bản: {metadata.get('scenario_name', metadata.get('scenario_id', ''))}",
            f"Mục đích: {metadata.get('purpose', '')}",
            f"Số chuyến: {metadata.get('n_flights', len(flights))}",
            f"Dataset seed: {metadata.get('dataset_seed', 'Không áp dụng')}",
            f"Fingerprint: {fingerprint[:8]}…" if fingerprint else "Fingerprint: ",
            f"ARR/DEP: {metadata.get('operation_distribution', {})}",
            f"RECAT: {metadata.get('recat_distribution', {})}",
            f"Runway: {metadata.get('runway_distribution', {})}",
            f"Target: {metadata.get('target_time_min', '')}–{metadata.get('target_time_max', '')} giây",
            f"Headway min/median/max: {metadata.get('target_headway_min', '')}/"
            f"{metadata.get('target_headway_median', '')}/{metadata.get('target_headway_max', '')} giây",
            f"Mức độ tắc nghẽn: {congestion.get('level', '')}",
        ]
        self.data_summary_label.setText(" | ".join(rows))

    def start_run(self) -> None:
        try:
            config = self.validate_run_configuration()
        except Exception as exc:
            self._show_user_error("Lỗi cấu hình", str(exc))
            return

        self.current_result = None
        self.current_config = config
        self.reporting_tables = None
        self.export_button.setEnabled(False)
        self._last_progress_value = 0
        self.progress_bar.setValue(0)
        self._append_run_separator()
        self._show_empty_state()
        self.update_input_preview()
        self.append_log(f"[INFO] Bắt đầu chạy mô phỏng: mode={config.run_mode}, policies={config.policies}, noise={config.noise_profiles}")
        self.set_run_state("running")

        self.cancellation_token = CancellationToken()
        self.worker = SimulationWorker(
            self.service,
            config,
            self.cancellation_token,
            flights=self.current_input_flights,
        )
        self.worker_thread = QThread(self)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.started.connect(lambda: self.status_label.setText("Đang chạy"))
        self.worker.progress.connect(self.on_progress)
        self.worker.log.connect(self.append_log)
        self.worker.result.connect(self.on_result)
        self.worker.error.connect(self.on_error)
        self.worker.cancelled.connect(self.on_cancelled)
        self.worker.finished.connect(self.on_finished)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self._thread_finished)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.start()

    def stop_run(self) -> None:
        if self.cancellation_token is not None:
            self.cancellation_token.cancel()
            self.set_run_state("cancelling")
            self.append_log("[WARNING] Đã gửi yêu cầu dừng")

    def export_results(self) -> None:
        if self.current_result is None:
            return
        directory = QFileDialog.getExistingDirectory(self, "Chọn thư mục xuất kết quả")
        if not directory:
            return
        self.set_run_state("exporting")
        self.append_log(f"[INFO] Bắt đầu xuất kết quả: {directory}")
        self.export_worker = ExportWorker(
            self.service,
            self.current_result,
            Path(directory),
            {
                "export_csv": True,
                "export_excel": True,
                "export_png": True,
                "export_json": True,
            },
        )
        self.export_thread = QThread(self)
        self.export_worker.moveToThread(self.export_thread)
        self.export_thread.started.connect(self.export_worker.run)
        self.export_worker.log.connect(self.append_log)
        self.export_worker.result.connect(self.on_export_result)
        self.export_worker.error.connect(self.on_export_error)
        self.export_worker.finished.connect(self.export_thread.quit)
        self.export_worker.finished.connect(self.export_worker.deleteLater)
        self.export_thread.finished.connect(self._export_thread_finished)
        self.export_thread.finished.connect(self.export_thread.deleteLater)
        self.export_thread.start()

    def on_progress(self, done: int, total: int, payload: object) -> None:
        value = int(100 * done / total) if total else 0
        value = max(self._last_progress_value, min(100, value))
        self._last_progress_value = value
        self.progress_bar.setValue(value)
        unit = "lượt chạy" if self.current_config and self.current_config.run_mode == "monte_carlo" else "policy"
        self.status_label.setText(f"Đang chạy {done}/{total} {unit}")

    def append_log(self, message: str) -> None:
        self.log_text.append(message)
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
        self.statusBar().showMessage(message)

    def clear_log(self) -> None:
        self.log_text.clear()

    def copy_log(self) -> None:
        QApplication.clipboard().setText(self.log_text.toPlainText())

    def on_result(self, result: object) -> None:
        self.display_result(result)
        self.progress_bar.setValue(100)
        self._last_progress_value = 100
        if self._result_has_errors(result):
            self.set_run_state("completed_with_errors")
            self.append_log("[WARNING] Hoan thanh voi loi; xem KPI/Rolling horizon de biet policy that bai")
            for message in self._failed_policy_messages(result):
                self.append_log(f"[WARNING] {message}")
        else:
            self.set_run_state("completed")
            self.append_log("[INFO] Hoàn thành mô phỏng")

    def on_error(self, error: object) -> None:
        message = getattr(error, "message", str(error))
        detail = getattr(error, "detail", "")
        category = self._error_category(message)
        self.append_log(f"[ERROR] {category}: {message}")
        if detail:
            self.append_log(detail)
        self.set_run_state("error")
        QMessageBox.critical(self, category, message)

    def on_cancelled(self, partial_result: object) -> None:
        if partial_result is not None:
            self.display_result(partial_result)
        else:
            self.current_result = None
        self.set_run_state("cancelled")
        self.append_log("[WARNING] Đã dừng")

    def on_finished(self) -> None:
        self.cancellation_token = None

    def _thread_finished(self) -> None:
        self.worker = None
        self.worker_thread = None

    def _set_running(self, running: bool) -> None:
        self.set_run_state("running" if running else "idle")

    def set_run_state(self, state: str) -> None:
        self.run_state = state
        is_running = state == "running"
        is_cancelling = state == "cancelling"
        is_exporting = state == "exporting"
        busy = is_running or is_cancelling or is_exporting

        self.run_button.setEnabled(not busy)
        self.stop_button.setEnabled(is_running)
        self.export_button.setEnabled((self.current_result is not None) and not busy)
        for control in self.config_controls:
            control.setEnabled(not busy)

        labels = {
            "idle": "Sẵn sàng",
            "running": "Đang chạy",
            "cancelling": "Đang dừng...",
            "completed": "Hoàn thành",
            "completed_with_errors": "Hoàn thành với lỗi",
            "cancelled": "Đã dừng",
            "error": "Lỗi",
            "exporting": "Đang xuất kết quả...",
        }
        self.status_label.setText(labels.get(state, state))
        if state in {"idle", "error", "cancelled"} and self.progress_bar.value() == 100 and state != "idle":
            self.progress_bar.setValue(min(self._last_progress_value, 99))

    def validate_run_configuration(self) -> SimulationConfig:
        if self.current_input_flights is None or len(self.current_input_flights) == 0:
            self.generate_data_button.setFocus()
            raise ValueError("Chưa có dữ liệu. Hãy bấm 'Sinh dữ liệu' hoặc chọn file CSV hợp lệ trước khi chạy.")
        config = self.build_config()
        if not config.policies:
            raise ValueError("Cần chọn ít nhất một chính sách.")
        if config.rolling_step <= 0:
            raise ValueError("Rolling step phải > 0.")
        if config.freeze_horizon < 0:
            raise ValueError("Freeze horizon phải >= 0.")
        if config.lookahead_horizon <= config.freeze_horizon:
            raise ValueError("Lookahead horizon phải > freeze horizon.")
        if config.n_replications < 1:
            raise ValueError("Số replication phải >= 1.")
        if config.run_mode == "monte_carlo" and not config.noise_profiles:
            raise ValueError("Monte Carlo cần ít nhất một noise profile.")
        if "milp_rolling" in config.policies and config.lookahead_horizon <= config.freeze_horizon:
            raise ValueError("MILP rolling cần lookahead horizon > freeze horizon.")
        return config

    def _append_run_separator(self) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if self.log_text.toPlainText():
            self.log_text.append("")
        self.append_log(f"===== Run {stamp} =====")

    def _show_user_error(self, title: str, message: str) -> None:
        self.append_log(f"[ERROR] {title}: {message}")
        QMessageBox.warning(self, title, message)

    @staticmethod
    def _error_category(message: str) -> str:
        lower = message.lower()
        if "file" in lower or "data" in lower or "dữ liệu" in lower:
            return "Lỗi dữ liệu đầu vào"
        if "config" in lower or "horizon" in lower or "policy" in lower:
            return "Lỗi cấu hình"
        if "solver" in lower or "infeasible" in lower or "no solution" in lower:
            return "Solver không tìm được nghiệm"
        if "cancel" in lower or "dừng" in lower:
            return "Run bị hủy"
        if "export" in lower or "xuất" in lower:
            return "Lỗi xuất kết quả"
        return "Lỗi không xác định"

    def on_export_result(self, manifest: object) -> None:
        count = len(getattr(manifest, "created_files", []))
        failed = getattr(manifest, "failed_files", [])
        output_dir = getattr(manifest, "output_dir", "")
        if getattr(manifest, "success", False):
            QMessageBox.information(self, "Xuất kết quả", f"Đã tạo {count} file.")
        else:
            QMessageBox.warning(
                self,
                "Xuất kết quả",
                f"Đã tạo {count} file, {len(failed)} file lỗi.",
            )
        self.append_log(f"[INFO] Xuất kết quả: {count} file, lỗi={len(failed)}, thư mục={output_dir}")
        if failed:
            self.append_log(f"[WARNING] Export failed files: {failed}")
        self.set_run_state("completed")

    def on_export_error(self, error: object) -> None:
        message = getattr(error, "message", str(error))
        detail = getattr(error, "detail", "")
        self.append_log(f"[ERROR] Lỗi xuất kết quả: {message}")
        if detail:
            self.append_log(detail)
        self.set_run_state("error")
        QMessageBox.critical(self, "Lỗi xuất kết quả", message)

    def _export_thread_finished(self) -> None:
        self.export_worker = None
        self.export_thread = None

    def display_result(self, result: object) -> None:
        self.current_result = result
        try:
            self.reporting_tables = self._build_tables_for_result(result)
        except Exception as exc:
            self.reporting_tables = None
            self.append_log(f"[ERROR] Không dựng được reporting tables: {exc}")
            self.append_log(traceback.format_exc())
            self._show_empty_state()
            return

        self.refresh_data_tab()
        self._rebuild_policy_selectors()
        self._rebuild_comparison_noise_selector()
        self.refresh_schedule_tab()
        self.refresh_rolling_tab()
        self.refresh_kpi_tab()
        self.refresh_comparison_tab()

    def refresh_data_tab(self) -> None:
        if self.reporting_tables is None:
            self.input_flights_model.set_dataframe(empty_table("input_flights"))
            self.data_status_label.setText("Chưa có dữ liệu chuyến bay")
            return
        flights = self.reporting_tables.input_flights
        self.input_flights_model.set_dataframe(self._display_input_flights(flights))
        self.data_status_label.setText(f"Dữ liệu chuyến bay: {len(flights)} chuyến")

    def refresh_schedule_tab(self) -> None:
        if self.reporting_tables is None:
            return
        policy = self._selected_policy()
        planned = self._filter_policy(self.reporting_tables.planned_schedules, policy)
        actual = self._filter_policy(self.reporting_tables.actual_schedules, policy)
        self.planned_model.set_dataframe(self._schedule_columns(planned))
        self.actual_model.set_dataframe(self._schedule_columns(actual))

        if not policy or (len(planned) == 0 and len(actual) == 0):
            self.gantt_panel.clear("Không có dữ liệu lịch cho policy đang chọn")
            return
        self._safe_render(
            "Gantt",
            lambda: self.gantt_panel.set_figure(
                plotting.plot_schedule_gantt(planned, actual, POLICY_LABELS.get(policy, policy))
            ),
            lambda message: self.gantt_panel.clear(message),
        )

    def refresh_rolling_tab(self) -> None:
        if self.reporting_tables is None:
            return
        policy = "milp_rolling"
        epoch_log = self._filter_policy(self.reporting_tables.epoch_log, policy)
        metrics = self.reporting_tables.policy_metrics
        rolling_metric = metrics[metrics["policy"] == policy] if len(metrics) and "policy" in metrics.columns else pd.DataFrame()
        if len(epoch_log) == 0:
            message = "Dữ liệu rolling horizon chỉ áp dụng cho MILP rolling."
            self.rolling_status_label.setText(message)
            self.epoch_model.set_dataframe(empty_table("epoch_log"))
            self.epoch_detail_text.setPlainText(message)
            self.rolling_timeline_panel.clear(message)
            return

        if len(rolling_metric):
            row = rolling_metric.iloc[0]
            message = (
                f"Rolling horizon: {len(epoch_log)} epoch | "
                f"status={row.get('status')} | "
                f"termination_reason={row.get('termination_reason')} | "
                f"n_executed={row.get('n_executed')}/{row.get('n_flights')} | "
                f"violations={row.get('violation_count')}"
            )
        else:
            message = f"Rolling horizon: {len(epoch_log)} epoch"
        self.rolling_status_label.setText(message)
        display = epoch_log.copy()
        for column in ("executed_ids", "committed_ids", "planned_ids", "future_ids", "changed_flight_ids", "disturbed_flight_ids"):
            if column in display.columns:
                display[column] = display[column].map(self._short_list)
        self.epoch_model.set_dataframe(serialize_table(display))
        self._set_epoch_detail(epoch_log.iloc[0])
        self._safe_render(
            "Rolling timeline",
            lambda: self.rolling_timeline_panel.set_figure(plotting.plot_rolling_timeline(epoch_log)),
            lambda message: self.rolling_timeline_panel.clear(message),
        )

    def refresh_kpi_tab(self) -> None:
        if self.reporting_tables is None:
            return
        metrics = self.reporting_tables.policy_metrics
        self.kpi_model.set_dataframe(self._kpi_columns(metrics))
        self.kpi_metric_combo.setEnabled(len(metrics) > 0)
        self._update_kpi_summary(metrics)
        excluded = self._comparison_exclusions(metrics)
        if excluded:
            self.kpi_summary_label.setText(
                self.kpi_summary_label.text()
                + " | Loại khỏi chart: "
                + ", ".join(excluded)
            )
        metric = self.kpi_metric_combo.currentText() or "mean_delay"
        if len(metrics) == 0 or metric not in metrics.columns:
            self.kpi_chart_panel.clear("Không có dữ liệu KPI cho metric đang chọn")
            return
        self._safe_render(
            "KPI chart",
            lambda: self.kpi_chart_panel.set_figure(plotting.plot_policy_comparison(metrics, metric)),
            lambda message: self.kpi_chart_panel.clear(message),
        )

    def refresh_comparison_tab(self) -> None:
        if self.reporting_tables is None:
            return
        tables = self.reporting_tables
        metric = self.comparison_metric_combo.currentText() or "mean_delay"
        chart_type = self.comparison_chart_combo.currentText() or MC_CHART_TYPES[0]
        noise_profile = self.comparison_noise_combo.currentText()
        has_mc = len(tables.monte_carlo_raw) > 0

        self.comparison_metric_combo.setEnabled(True)
        self.comparison_noise_combo.setEnabled(has_mc)
        self.comparison_chart_combo.setEnabled(has_mc)

        if has_mc:
            table = tables.monte_carlo_summary if chart_type != MC_CHART_TYPES[0] else tables.monte_carlo_raw
            self.comparison_model.set_dataframe(serialize_table(table))
            self.comparison_status_label.setText("Monte Carlo comparison")
            self._safe_render(
                "Monte Carlo comparison",
                lambda: self._render_monte_carlo_chart(metric, chart_type, noise_profile),
                lambda message: self.comparison_chart_panel.clear(message),
            )
            return

        metrics = tables.policy_metrics
        self.comparison_model.set_dataframe(self._kpi_columns(metrics))
        excluded = self._comparison_exclusions(metrics)
        if excluded:
            self.comparison_status_label.setText(
                "Single experiment comparison | Loại khỏi chart: "
                + ", ".join(excluded)
            )
        else:
            self.comparison_status_label.setText("Single experiment comparison")
        if len(metrics) == 0 or metric not in metrics.columns:
            self.comparison_chart_panel.clear("Không có dữ liệu so sánh")
            return
        self._safe_render(
            "Policy comparison",
            lambda: self.comparison_chart_panel.set_figure(plotting.plot_policy_comparison(metrics, metric)),
            lambda message: self.comparison_chart_panel.clear(message),
        )

    def _render_monte_carlo_chart(self, metric: str, chart_type: str, noise_profile: str) -> None:
        tables = self.reporting_tables
        if tables is None:
            return
        selected_noise = noise_profile if noise_profile and noise_profile != "Tất cả" else None
        if chart_type == MC_CHART_TYPES[0]:
            figure = plotting.plot_metric_distribution(tables.monte_carlo_raw, metric, selected_noise)
        elif chart_type == MC_CHART_TYPES[1]:
            summary = self._filter_noise(tables.monte_carlo_summary, selected_noise)
            figure = plotting.plot_metric_with_ci(summary, metric)
        else:
            paired = self._filter_noise(tables.paired_summary, selected_noise)
            figure = plotting.plot_paired_policy_delta(paired, metric, baseline="fcfs")
        self.comparison_chart_panel.set_figure(figure)

    def _on_epoch_selected(self, index) -> None:
        if self.reporting_tables is None or not index.isValid():
            return
        policy = self._selected_policy()
        epoch_log = self._filter_policy(self.reporting_tables.epoch_log, policy)
        row = index.row()
        if 0 <= row < len(epoch_log):
            self._set_epoch_detail(epoch_log.iloc[row])

    def _set_epoch_detail(self, row: pd.Series) -> None:
        keys = [
            "n_executed",
            "n_committed",
            "n_planned",
            "n_future",
            "solver_status",
            "solve_time",
            "executed_ids",
            "committed_ids",
            "planned_ids",
            "future_ids",
            "boundary_before",
            "boundary_after",
        ]
        lines = [f"epoch_index: {row.get('epoch_index')}"]
        for key in keys:
            lines.append(f"{key}: {row.get(key)}")
        self.epoch_detail_text.setPlainText("\n\n".join(lines))

    def _build_tables_for_result(self, result: object) -> ReportingTables:
        if hasattr(result, "policy_results"):
            return build_reporting_tables(experiment_result=result)
        if hasattr(result, "raw_results") and hasattr(result, "summary"):
            return build_reporting_tables(monte_carlo_result=result)
        if hasattr(result, "epoch_results") and hasattr(result, "final_schedule"):
            return build_reporting_tables(closed_loop_result=result)
        raise TypeError(f"Unsupported result type: {type(result).__name__}")

    def _rebuild_policy_selectors(self) -> None:
        if self.reporting_tables is None:
            return
        current = self._selected_policy()
        policies = []
        for df in (
            self.reporting_tables.policy_metrics,
            self.reporting_tables.planned_schedules,
            self.reporting_tables.actual_schedules,
            self.reporting_tables.epoch_log,
        ):
            if "policy" in df.columns:
                policies.extend(str(value) for value in df["policy"].dropna().unique())
        ordered = [policy for policy in POLICY_LABELS if policy in policies]
        ordered.extend(policy for policy in policies if policy not in ordered)
        ordered = list(dict.fromkeys(ordered))

        self.schedule_policy_combo.blockSignals(True)
        self.schedule_policy_combo.clear()
        for policy in ordered:
            self.schedule_policy_combo.addItem(POLICY_LABELS.get(policy, policy), policy)
        if current in ordered:
            self.schedule_policy_combo.setCurrentIndex(ordered.index(current))
        elif "milp_rolling" in ordered:
            self.schedule_policy_combo.setCurrentIndex(ordered.index("milp_rolling"))
        self.schedule_policy_combo.setEnabled(bool(ordered))
        self.schedule_policy_combo.blockSignals(False)

    def _rebuild_comparison_noise_selector(self) -> None:
        if self.reporting_tables is None:
            return
        profiles = []
        for df in (self.reporting_tables.monte_carlo_raw, self.reporting_tables.monte_carlo_summary):
            if "noise_profile" in df.columns:
                profiles.extend(str(value) for value in df["noise_profile"].dropna().unique())
        profiles = list(dict.fromkeys(profiles))
        self.comparison_noise_combo.blockSignals(True)
        self.comparison_noise_combo.clear()
        self.comparison_noise_combo.addItem("Tất cả")
        for profile in profiles:
            self.comparison_noise_combo.addItem(profile)
        self.comparison_noise_combo.setEnabled(bool(profiles))
        self.comparison_noise_combo.blockSignals(False)

    def _selected_policy(self) -> str:
        return str(self.schedule_policy_combo.currentData() or "")

    @staticmethod
    def _filter_policy(df: pd.DataFrame, policy: str) -> pd.DataFrame:
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=getattr(df, "columns", []))
        if policy and "policy" in df.columns:
            return df[df["policy"] == policy].copy()
        return df.copy()

    @staticmethod
    def _filter_noise(df: pd.DataFrame, noise_profile: str | None) -> pd.DataFrame:
        if df is None:
            return pd.DataFrame()
        if noise_profile and "noise_profile" in df.columns:
            return df[df["noise_profile"] == noise_profile].copy()
        return df.copy()

    @staticmethod
    def _display_input_flights(flights: pd.DataFrame) -> pd.DataFrame:
        if flights is None or len(flights) == 0:
            return pd.DataFrame(columns=[
                "flight_id", "operation_type", "runway", "recat",
                "target_time", "earliest", "latest",
            ])
        df = flights.copy()
        rename = {
            "id": "flight_id",
            "operation": "operation_type",
            "target": "target_time (giây)",
            "earliest": "earliest (giây)",
            "latest": "latest (giây)",
        }
        df = df.rename(columns=rename)
        columns = [
            "flight_id", "operation_type", "runway", "recat",
            "target_time (giây)", "earliest (giây)", "latest (giây)",
        ]
        return df[[column for column in columns if column in df.columns]]

    @staticmethod
    def _schedule_columns(schedule: pd.DataFrame) -> pd.DataFrame:
        columns = [
            "flight_id", "operation_type", "runway", "recat",
            "target_time", "planned_start", "actual_start",
            "actual_end", "delay", "status",
        ]
        if schedule is None or len(schedule) == 0:
            return pd.DataFrame(columns=columns)
        out = schedule[[column for column in columns if column in schedule.columns]].copy()
        out = out.rename(columns={
            "target_time": "target_time (giây)",
            "planned_start": "planned_start (giây)",
            "actual_start": "actual_start (giây)",
            "actual_end": "actual_end (giây)",
            "delay": "delay (giây)",
        })
        return serialize_table(out)

    @staticmethod
    def _kpi_columns(metrics: pd.DataFrame) -> pd.DataFrame:
        columns = [
            "policy", "n_flights", "n_executed", "total_delay",
            "mean_delay", "p95_delay", "max_delay", "throughput",
            "runway_utilization", "solve_time", "wall_time",
            "n_reschedules", "violation_count", "success", "status",
            "termination_reason", "coverage_status", "comparison_eligible",
        ]
        if metrics is None or len(metrics) == 0:
            return pd.DataFrame(columns=columns)
        return serialize_table(metrics[[column for column in columns if column in metrics.columns]])

    def _update_kpi_summary(self, metrics: pd.DataFrame) -> None:
        policy = self._selected_policy()
        if metrics is None or len(metrics) == 0 or "policy" not in metrics.columns:
            self.kpi_summary_label.setText("Chưa có KPI")
            return
        row_df = metrics[metrics["policy"] == policy] if policy else metrics.head(1)
        if len(row_df) == 0:
            row_df = metrics.head(1)
        row = row_df.iloc[0]
        self.kpi_summary_label.setText(
            " | ".join([
                f"Policy: {POLICY_LABELS.get(str(row.get('policy')), row.get('policy'))}",
                f"Trạng thái: {row.get('status', '')}",
                f"Coverage: {row.get('n_executed', '')}/{row.get('n_flights', '')}",
                f"Tổng độ trễ: {row.get('total_delay', '')}",
                f"Độ trễ TB: {row.get('mean_delay', '')}",
                f"P95: {row.get('p95_delay', '')}",
                f"Thông lượng: {row.get('throughput', '')}",
                f"Vi phạm: {row.get('violation_count', '')}",
            ])
        )

    @staticmethod
    def _comparison_exclusions(metrics: pd.DataFrame) -> list[str]:
        if metrics is None or len(metrics) == 0 or "policy" not in metrics.columns:
            return []
        if "comparison_eligible" in metrics.columns:
            mask = metrics["comparison_eligible"] != True  # noqa: E712
        elif "success" in metrics.columns:
            mask = metrics["success"] != True  # noqa: E712
        else:
            return []
        excluded = []
        for _, row in metrics.loc[mask].iterrows():
            policy = str(row.get("policy"))
            reason = row.get("termination_reason") or row.get("status") or "partial"
            n_executed = row.get("n_executed", "?")
            n_flights = row.get("n_flights", "?")
            excluded.append(f"{POLICY_LABELS.get(policy, policy)} ({n_executed}/{n_flights}, {reason})")
        return excluded

    @staticmethod
    def _result_has_errors(result: object) -> bool:
        if hasattr(result, "validation_summary"):
            summary = getattr(result, "validation_summary") or {}
            if summary.get("status") == "completed_with_errors":
                return True
            if summary.get("failed_policies"):
                return True
        if hasattr(result, "run_metadata"):
            metadata = getattr(result, "run_metadata") or {}
            if int(metadata.get("n_runs_failed", 0) or 0) > 0:
                return True
        if hasattr(result, "success"):
            return not bool(getattr(result, "success"))
        return False

    @staticmethod
    def _failed_policy_messages(result: object) -> list[str]:
        messages = []
        if hasattr(result, "policy_results"):
            for policy, policy_result in getattr(result, "policy_results").items():
                metrics = policy_result.metrics
                ok = (
                    bool(policy_result.success)
                    and int(metrics.n_executed) == int(metrics.n_flights)
                    and int(metrics.violation_count) == 0
                )
                if not ok:
                    reason = policy_result.run_metadata.get("termination_reason") or policy_result.status
                    messages.append(
                        f"Policy {policy} failed: status={policy_result.status}, "
                        f"termination_reason={reason}, "
                        f"n_executed={metrics.n_executed}/{metrics.n_flights}, "
                        f"violation_count={metrics.violation_count}"
                    )
        return messages

    @staticmethod
    def _short_list(value) -> str:
        if not isinstance(value, (list, tuple, set, frozenset)):
            return str(value)
        items = list(value)
        if len(items) <= 5:
            return ", ".join(str(item) for item in items)
        return ", ".join(str(item) for item in items[:5]) + f" ... (+{len(items) - 5})"

    def _safe_render(self, name: str, render: Callable[[], None], fallback: Callable[[str], None]) -> None:
        try:
            render()
        except Exception as exc:
            message = f"Lỗi render {name}: {exc}"
            fallback(message)
            self.append_log(f"[ERROR] {message}")
            self.append_log(traceback.format_exc())

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        busy = (
            (self.worker_thread is not None and self.worker_thread.isRunning())
            or (self.export_thread is not None and self.export_thread.isRunning())
        )
        if busy:
            answer = QMessageBox.question(
                self,
                "Đang chạy",
                "Tác vụ vẫn đang chạy. Bạn muốn gửi yêu cầu dừng và đóng cửa sổ?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            if self.worker_thread is not None and self.worker_thread.isRunning():
                self.stop_run()
                self.worker_thread.quit()
                self.worker_thread.wait(3000)
            if self.export_thread is not None and self.export_thread.isRunning():
                self.export_thread.quit()
                self.export_thread.wait(3000)
                if self.export_thread is not None and self.export_thread.isRunning():
                    self.append_log("[WARNING] Export vẫn đang chạy; giữ cửa sổ mở để tránh bỏ rơi thread.")
                    event.ignore()
                    return
        super().closeEvent(event)


def get_or_create_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app
