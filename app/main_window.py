"""Main window of the VVTS MILP-DES desktop application.

All processing goes through app.core_adapter (which itself only calls
the validated core in package ``chapter3``). CBC and Monte Carlo run on
worker threads so the UI stays responsive. There are deliberately NO
rolling-horizon, CPS, freeze/lookahead or fixed-time options anywhere.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from app import APP_TITLE
from app import core_adapter as ca
from app.charts import (
    build_gantt_figure, build_kpi_figure, build_mc_box_figure,
    build_mc_diff_figure,
)
from app.workers import FunctionWorker

OK_COLOR = QColor("#1e7d32")     # green — passed / no violation
BAD_COLOR = QColor("#c62828")    # red — violation

ACADEMIC_NOTES = (
    "• DES là mô phỏng sự kiện rời rạc, không phải mô phỏng hoạt ảnh.   "
    "• DES không nhiễu kiểm chứng tính nhất quán của lịch.   "
    "• Monte Carlo lặp DES dưới nhiều bộ nhiễu để đánh giá độ bền.   "
    "• FCFS và MILP dùng cùng seed/noise map trong từng lần lặp để so sánh "
    "ghép cặp công bằng.   "
    "• 25L là tài nguyên dùng chung cho cất cánh và cắt ngang."
)

DES_METRICS = [
    ("reproduce", "Tái hiện đúng lịch"),
    ("max_dev", "Độ lệch lớn nhất (s)"),
    ("overlaps", "Chồng lấn 25L (lần)"),
    ("exceed", "Vượt W_cross (lần)"),
    ("total", "Tổng trễ thực hiện (s)"),
    ("mean", "Trễ trung bình (s)"),
    ("max", "Trễ lớn nhất (s)"),
    ("p95", "Trễ P95 (s)"),
]

DES_EVENT_COLUMNS = [
    ("flight_id", "Mã chuyến"), ("operation", "ARR/DEP"),
    ("planned_start", "Kế hoạch (s)"), ("actual_start", "Thực hiện (s)"),
    ("deviation", "Độ lệch (s)"),
    ("crossing_wait_actual", "Chờ 25L (s)"),
    ("activity", "Hoạt động"),
]

MC_CARDS = [
    ("fcfs_mean", "Tổng trễ TB – FCFS"),
    ("milp_mean", "Tổng trễ TB – MILP"),
    ("diff", "Chênh lệch TB (FCFS − MILP)"),
    ("reduction", "Mức giảm"),
    ("ci", "KTC 95% của Δ trung bình"),
    ("better", "MILP tốt hơn"),
    ("fcfs_better", "FCFS tốt hơn"),
    ("ties", "Số lần hòa"),
    ("overlaps", "Chồng lấn 25L (tổng)"),
    ("exceed", "Vượt W_cross (tổng)"),
]

MC_TABLE_COLUMNS = ["Lần lặp", "Trễ FCFS (s)", "Trễ MILP (s)",
                    "FCFS − MILP (s)", "Phương pháp tốt hơn"]

TABLE_COLUMNS = [
    ("id", "Mã chuyến"), ("recat", "RECAT"), ("operation", "ARR/DEP"),
    ("runway", "Đường băng"), ("target", "Mục tiêu Tᵢ (s)"),
    ("scheduled_time", "Lập lịch tᵢ (s)"), ("delay", "Độ trễ dᵢ (s)"),
    ("crossing_time", "Cắt 25L cᵢ (s)"), ("crossing_wait", "Chờ cắt qᵢ (s)"),
]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1420, 860)

        self.data: dict | None = None
        self.results: dict[str, dict] = {}        # "fcfs"/"milp" -> adapter dict
        self.des_result: dict | None = None
        self.mc_result: dict | None = None
        self._one_rep_result: dict | None = None
        self.results_dir: Path = ca.default_results_dir()
        self._workers: list[FunctionWorker] = []

        self._build_ui()
        self._try_load_default()

    # ── UI construction ──────────────────────────────────────────────────
    def _build_ui(self):
        root = QWidget()
        layout = QVBoxLayout(root)

        header = QLabel(APP_TITLE)
        f = QFont()
        f.setPointSize(13)
        f.setBold(True)
        header.setFont(f)
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        note = QLabel(ca.DATA_PROVENANCE_NOTE)
        note.setWordWrap(True)
        note.setStyleSheet("color: #444; font-style: italic;")
        layout.addWidget(note)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_controls())
        split.addWidget(self._build_tabs())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("Sẵn sàng")
        self.setCentralWidget(root)

    def _build_controls(self) -> QWidget:
        panel = QWidget()
        panel.setMaximumWidth(330)
        v = QVBoxLayout(panel)

        g_data = QGroupBox("Dữ liệu đầu vào")
        gv = QVBoxLayout(g_data)
        self.btn_default = QPushButton("Nạp bộ VVTS mặc định (50 chuyến)")
        self.btn_default.clicked.connect(self._try_load_default)
        self.btn_csv = QPushButton("Chọn tệp CSV khác…")
        self.btn_csv.clicked.connect(self._choose_csv)
        self.lbl_data = QLabel("Chưa nạp dữ liệu")
        self.lbl_data.setWordWrap(True)
        gv.addWidget(self.btn_default)
        gv.addWidget(self.btn_csv)
        gv.addWidget(self.lbl_data)
        v.addWidget(g_data)

        g_sched = QGroupBox("Lập lịch (R1–R5, λ = 1)")
        gs = QVBoxLayout(g_sched)
        self.btn_fcfs = QPushButton("Lập lịch FCFS")
        self.btn_fcfs.clicked.connect(lambda: self._run_scheduling(["fcfs"]))
        self.btn_milp = QPushButton("Tối ưu MILP")
        self.btn_milp.clicked.connect(lambda: self._run_scheduling(["milp"]))
        self.btn_both = QPushButton("Chạy và so sánh cả hai")
        self.btn_both.clicked.connect(lambda: self._run_scheduling(["fcfs", "milp"]))
        gs.addWidget(self.btn_fcfs)
        gs.addWidget(self.btn_milp)
        gs.addWidget(self.btn_both)
        v.addWidget(g_sched)

        g_des = QGroupBox("DES – kiểm chứng lịch")
        gd = QVBoxLayout(g_des)
        self.btn_des0 = QPushButton("Kiểm chứng không nhiễu")
        self.btn_des0.clicked.connect(self._run_des_zero)
        gd.addWidget(self.btn_des0)
        row = QHBoxLayout()
        row.addWidget(QLabel("σ ETA (s):"))
        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.0, 600.0)
        self.spin_sigma.setValue(60.0)
        row.addWidget(self.spin_sigma)
        gd.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Seed:"))
        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 10**9)
        self.spin_seed.setValue(12345)
        row.addWidget(self.spin_seed)
        row.addWidget(QLabel("Số lặp:"))
        self.spin_reps = QSpinBox()
        self.spin_reps.setRange(2, 100)
        self.spin_reps.setValue(100)
        row.addWidget(self.spin_reps)
        gd.addLayout(row)
        self.btn_mc = QPushButton("Mô phỏng Monte Carlo có nhiễu")
        self.btn_mc.clicked.connect(self._run_mc)
        gd.addWidget(self.btn_mc)
        v.addWidget(g_des)

        g_exp = QGroupBox("Xuất kết quả")
        ge = QVBoxLayout(g_exp)
        self.btn_dir = QPushButton("Chọn thư mục kết quả…")
        self.btn_dir.clicked.connect(self._choose_results_dir)
        self.lbl_dir = QLabel(str(self.results_dir))
        self.lbl_dir.setWordWrap(True)
        self.btn_export = QPushButton("Xuất lịch + KPI (CSV/JSON)")
        self.btn_export.clicked.connect(self._export_all)
        self.btn_png = QPushButton("Xuất biểu đồ (PNG)")
        self.btn_png.clicked.connect(self._export_png)
        ge.addWidget(self.btn_dir)
        ge.addWidget(self.lbl_dir)
        ge.addWidget(self.btn_export)
        ge.addWidget(self.btn_png)
        v.addWidget(g_exp)

        v.addStretch(1)
        return panel

    def _build_tabs(self) -> QWidget:
        self.tabs = QTabWidget()

        # Tab 1: schedule tables
        w = QWidget()
        tv = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Hiển thị lịch:"))
        self.cmb_policy = QComboBox()
        self.cmb_policy.addItems(["FCFS", "MILP"])
        self.cmb_policy.currentTextChanged.connect(self._refresh_table)
        row.addWidget(self.cmb_policy)
        row.addStretch(1)
        tv.addLayout(row)
        self.table = QTableWidget()
        self.table.setColumnCount(len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels([c[1] for c in TABLE_COLUMNS])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        tv.addWidget(self.table)
        self.tabs.addTab(w, "Bảng lịch")

        # Tab 2: KPI + comparison chart
        w = QWidget()
        kv = QVBoxLayout(w)
        self.txt_kpi = QPlainTextEdit()
        self.txt_kpi.setReadOnly(True)
        self.txt_kpi.setMaximumHeight(280)
        kv.addWidget(self.txt_kpi)
        self.kpi_canvas = FigureCanvas(build_kpi_figure(None, None))
        kv.addWidget(self.kpi_canvas, 1)
        self.tabs.addTab(w, "KPI && So sánh")

        # Tab 3: Gantt
        w = QWidget()
        gv = QVBoxLayout(w)
        self.gantt_canvas = FigureCanvas(build_gantt_figure(None, None))
        gv.addWidget(self.gantt_canvas)
        self.tabs.addTab(w, "Biểu đồ Gantt")

        # Tab 4: DES / Monte Carlo dashboard (3 sub-tabs)
        w = QWidget()
        dv = QVBoxLayout(w)
        notes = QLabel(ACADEMIC_NOTES)
        notes.setWordWrap(True)
        notes.setStyleSheet("color: #555; font-size: 8.5pt;")
        dv.addWidget(notes)
        self.des_tabs = QTabWidget()
        self.des_tabs.addTab(self._build_des_zero_tab(),
                             "DES kiểm chứng không nhiễu")
        self.des_tabs.addTab(self._build_mc_tab(), "Monte Carlo có nhiễu")
        w2 = QWidget()
        tv2 = QVBoxLayout(w2)
        self.txt_des = QPlainTextEdit()
        self.txt_des.setReadOnly(True)
        tv2.addWidget(self.txt_des)
        self.des_tabs.addTab(w2, "Chi tiết (văn bản)")
        dv.addWidget(self.des_tabs, 1)
        self.tabs.addTab(w, "DES / Monte Carlo")

        return self.tabs

    def _build_des_zero_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        note = QLabel("DES không nhiễu dùng để kiểm chứng khả năng tái hiện "
                      "lịch kế hoạch; DES không tối ưu lại lịch.")
        note.setWordWrap(True)
        note.setStyleSheet("font-style: italic;")
        v.addWidget(note)

        self.des_metric_table = QTableWidget(len(DES_METRICS), 2)
        self.des_metric_table.setHorizontalHeaderLabels(["FCFS", "MILP"])
        self.des_metric_table.setVerticalHeaderLabels(
            [m[1] for m in DES_METRICS])
        self.des_metric_table.setEditTriggers(QTableWidget.NoEditTriggers)
        # Keep all eight verification metrics visible at once during a
        # presentation; the event table below remains the scrollable detail.
        self.des_metric_table.verticalHeader().setDefaultSectionSize(28)
        self.des_metric_table.setMinimumHeight(285)
        self.des_metric_table.setMaximumHeight(285)
        v.addWidget(self.des_metric_table)

        row = QHBoxLayout()
        row.addWidget(QLabel("Lịch thực hiện cấp chuyến của:"))
        self.cmb_des_events = QComboBox()
        self.cmb_des_events.addItems(["FCFS", "MILP"])
        self.cmb_des_events.currentTextChanged.connect(
            self._refresh_des_events_table)
        row.addWidget(self.cmb_des_events)
        row.addStretch(1)
        v.addLayout(row)

        self.des_events_table = QTableWidget()
        self.des_events_table.setColumnCount(len(DES_EVENT_COLUMNS))
        self.des_events_table.setHorizontalHeaderLabels(
            [c[1] for c in DES_EVENT_COLUMNS])
        self.des_events_table.setEditTriggers(QTableWidget.NoEditTriggers)
        v.addWidget(self.des_events_table, 1)
        return w

    def _build_mc_tab(self) -> QWidget:
        content = QWidget()
        v = QVBoxLayout(content)

        cards = QGridLayout()
        self.mc_cards: dict[str, QLabel] = {}
        for i, (key, title) in enumerate(MC_CARDS):
            frame = QFrame()
            frame.setFrameShape(QFrame.StyledPanel)
            frame.setStyleSheet(
                "QFrame { background: #f4f6f8; border: 1px solid #ccc; "
                "border-radius: 6px; }")
            fv = QVBoxLayout(frame)
            fv.setContentsMargins(8, 6, 8, 6)
            t = QLabel(title)
            t.setStyleSheet("color: #666; font-size: 8pt; border: none;")
            t.setWordWrap(True)
            val = QLabel("–")
            vf = QFont()
            vf.setPointSize(11)
            vf.setBold(True)
            val.setFont(vf)
            val.setStyleSheet("border: none;")
            fv.addWidget(t)
            fv.addWidget(val)
            self.mc_cards[key] = val
            cards.addWidget(frame, i // 5, i % 5)
        v.addLayout(cards)

        charts_row = QHBoxLayout()
        self.mc_box_canvas = FigureCanvas(build_mc_box_figure(None))
        self.mc_box_canvas.setMinimumHeight(330)
        self.mc_diff_canvas = FigureCanvas(build_mc_diff_figure(None, None))
        self.mc_diff_canvas.setMinimumHeight(330)
        charts_row.addWidget(self.mc_box_canvas)
        charts_row.addWidget(self.mc_diff_canvas)
        v.addLayout(charts_row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Kết quả từng lần lặp:"))
        row.addStretch(1)
        self.btn_mc_csv = QPushButton("Xuất bảng CSV")
        self.btn_mc_csv.clicked.connect(self._export_mc_csv)
        self.btn_mc_png = QPushButton("Xuất 2 biểu đồ PNG")
        self.btn_mc_png.clicked.connect(self._export_mc_png)
        row.addWidget(self.btn_mc_csv)
        row.addWidget(self.btn_mc_png)
        v.addLayout(row)

        self.mc_table = QTableWidget()
        self.mc_table.setColumnCount(len(MC_TABLE_COLUMNS))
        self.mc_table.setHorizontalHeaderLabels(MC_TABLE_COLUMNS)
        self.mc_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.mc_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.mc_table.setMinimumHeight(240)
        v.addWidget(self.mc_table, 1)

        g_one = QGroupBox("Xem một lần mô phỏng (DES có nhiễu, cấp chuyến)")
        gv = QVBoxLayout(g_one)
        row = QHBoxLayout()
        row.addWidget(QLabel("Phương án:"))
        self.cmb_one_policy = QComboBox()
        self.cmb_one_policy.addItems(["FCFS", "MILP"])
        self.cmb_one_policy.currentTextChanged.connect(
            lambda _t: (self._on_one_rep_done(self._one_rep_result)
                        if self._one_rep_result else None))
        row.addWidget(self.cmb_one_policy)
        row.addWidget(QLabel("Lần lặp:"))
        self.spin_one_rep = QSpinBox()
        # Display repetitions as 1..N for users.  Internally Monte Carlo keeps
        # its zero-based index, so displayed repetition k maps to seed
        # base_seed + (k - 1).
        self.spin_one_rep.setRange(1, 100)
        self.spin_one_rep.setValue(1)
        row.addWidget(self.spin_one_rep)
        self.btn_one_run = QPushButton("Xem lần mô phỏng này")
        self.btn_one_run.clicked.connect(self._run_one_rep)
        row.addWidget(self.btn_one_run)
        row.addStretch(1)
        gv.addLayout(row)
        self.lbl_one_run = QLabel("Chưa chọn lần mô phỏng.")
        self.lbl_one_run.setWordWrap(True)
        gv.addWidget(self.lbl_one_run)
        self.one_run_table = QTableWidget()
        self.one_run_table.setColumnCount(len(DES_EVENT_COLUMNS))
        self.one_run_table.setHorizontalHeaderLabels(
            [c[1] for c in DES_EVENT_COLUMNS])
        self.one_run_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.one_run_table.setMinimumHeight(220)
        gv.addWidget(self.one_run_table)
        v.addWidget(g_one)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        return scroll

    # ── Helpers ──────────────────────────────────────────────────────────
    def _params(self):
        return ca.make_params()

    def _busy(self, on: bool, message: str = ""):
        for b in (self.btn_fcfs, self.btn_milp, self.btn_both, self.btn_des0,
                  self.btn_mc, self.btn_default, self.btn_csv):
            b.setEnabled(not on)
        self.progress.setVisible(on)
        self.progress.setRange(0, 0)
        self.statusBar().showMessage(message or ("Đang tính…" if on else "Sẵn sàng"))

    def _fail(self, tb: str):
        self._busy(False)
        QMessageBox.critical(self, "Lỗi", tb[-2500:])

    def _start_worker(self, fn, on_done, *args, with_progress=False, **kwargs):
        w = FunctionWorker(fn, *args, with_progress=with_progress, **kwargs)
        w.done.connect(on_done)
        w.failed.connect(self._fail)
        if with_progress:
            w.progressed.connect(self._on_progress)
        w.finished.connect(lambda: self._workers.remove(w))
        self._workers.append(w)
        w.start()

    def _on_progress(self, cur: int, tot: int):
        self.progress.setRange(0, tot)
        self.progress.setValue(cur)

    # ── Data loading ─────────────────────────────────────────────────────
    def _try_load_default(self):
        try:
            self._apply_data(ca.load_default_data())
        except Exception as e:
            QMessageBox.critical(self, "Lỗi nạp dữ liệu", str(e))

    def _choose_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn tệp dữ liệu chuyến bay", "", "CSV (*.csv)")
        if not path:
            return
        try:
            self._apply_data(ca.load_csv_data(path))
        except Exception as e:
            QMessageBox.critical(self, "Tệp CSV không hợp lệ", str(e))

    def _apply_data(self, data: dict):
        self.data = data
        self.results = {}
        self.des_result = None
        self.mc_result = None
        self._one_rep_result = None
        self.one_run_table.setRowCount(0)
        self.lbl_one_run.setText("Chưa chọn lần mô phỏng.")
        self.lbl_data.setText(
            f"Nguồn: {data['source']}\n"
            f"Số chuyến: {data['n']}  |  ARR: {data['n_arr']}  |  "
            f"DEP: {data['n_dep']}")
        self.statusBar().showMessage("Đã nạp dữ liệu — kiểm tra cấu trúc: đạt")
        self._refresh_all_views()

    # ── Scheduling ───────────────────────────────────────────────────────
    def _run_scheduling(self, policies: list[str]):
        if self.data is None:
            QMessageBox.warning(self, "Chưa có dữ liệu", "Hãy nạp dữ liệu trước.")
            return
        params = self._params()
        df = self.data["df"]

        def job():
            out = {}
            if "fcfs" in policies:
                out["fcfs"] = ca.run_fcfs(df, params)
            if "milp" in policies:
                out["milp"] = ca.run_milp(df, params)
            return out

        self._busy(True, "Đang lập lịch (CBC chạy nền, giao diện không khóa)…")
        self._start_worker(job, self._on_scheduling_done)

    def _on_scheduling_done(self, out: dict):
        self.results.update(out)
        self.des_result = None
        self.mc_result = None
        self._busy(False)
        msgs = []
        for name, res in out.items():
            if res["schedule"] is None:
                msgs.append(f"{name.upper()}: {res['status']} "
                            f"({res.get('infeasible_reason') or 'không có lịch'})")
            else:
                msgs.append(f"{name.upper()}: objective {res['objective']}")
        self.statusBar().showMessage(" | ".join(msgs))
        if "milp" in out:
            self.cmb_policy.setCurrentText("MILP")
        self._refresh_all_views()

    # ── DES ──────────────────────────────────────────────────────────────
    def _schedules_or_warn(self) -> dict | None:
        scheds = {k: v["schedule"] for k, v in self.results.items()
                  if v.get("schedule") is not None}
        if not scheds:
            QMessageBox.warning(self, "Chưa có lịch",
                                "Hãy lập lịch FCFS/MILP trước khi chạy DES.")
            return None
        return scheds

    def _run_des_zero(self):
        scheds = self._schedules_or_warn()
        if not scheds:
            return
        params = self._params()
        df = self.data["df"]
        self._busy(True, "DES kiểm chứng không nhiễu…")
        self._start_worker(ca.run_des_zero_noise, self._on_des_done,
                           df, scheds, params)

    def _on_des_done(self, out: dict):
        self.des_result = out
        self._busy(False)
        self.statusBar().showMessage("DES không nhiễu: xong")
        self._refresh_des_dashboard()
        self._refresh_des_text()
        self.tabs.setCurrentIndex(3)
        self.des_tabs.setCurrentIndex(0)

    def _run_mc(self):
        scheds = self._schedules_or_warn()
        if not scheds:
            return
        params = self._params()
        df = self.data["df"]
        self._busy(True, "Monte Carlo (cùng seed/noise cho FCFS và MILP)…")
        self._start_worker(
            ca.run_monte_carlo_paired, self._on_mc_done, df, scheds, params,
            int(self.spin_reps.value()), float(self.spin_sigma.value()),
            int(self.spin_seed.value()), with_progress=True)

    def _on_mc_done(self, out: dict):
        self.mc_result = out
        self._busy(False)
        try:
            path = self.results_dir / "monte_carlo_paired.csv"
            out["per_rep"].to_csv(path, index=False, encoding="utf-8-sig")
            self.statusBar().showMessage(
                f"Monte Carlo: xong — đã lưu {path}")
        except OSError as e:
            self.statusBar().showMessage(f"Monte Carlo: xong (không lưu được CSV: {e})")
        self.spin_one_rep.setRange(1, max(1, int(out["n_reps"])))
        self._refresh_mc_dashboard()
        self._refresh_des_text()
        self.tabs.setCurrentIndex(3)
        self.des_tabs.setCurrentIndex(1)

    def _run_one_rep(self):
        scheds = self._schedules_or_warn()
        if not scheds:
            return
        display_rep = int(self.spin_one_rep.value())
        rep_index = display_rep - 1
        if self.mc_result is not None:
            base_seed = int(self.mc_result["base_seed"])
            sigma = float(self.mc_result["eta_sigma"])
        else:
            base_seed = int(self.spin_seed.value())
            sigma = float(self.spin_sigma.value())
        seed = base_seed + rep_index
        params = self._params()
        df = self.data["df"]
        self._busy(True, f"DES một lần mô phỏng (lần lặp {display_rep}, "
                         f"seed {seed})…")
        self._start_worker(ca.run_des_single_rep, self._on_one_rep_done,
                           df, scheds, params, seed, sigma)

    def _on_one_rep_done(self, out: dict):
        self._one_rep_result = out
        self._busy(False)
        name = self.cmb_one_policy.currentText().lower()
        blob = out["policies"].get(name)
        if blob is None:
            self.lbl_one_run.setText("Không có lịch cho phương án đã chọn.")
            return
        k = blob["kpis"]
        self.lbl_one_run.setText(
            f"Seed {out['seed']}, σ ETA {out['eta_sigma']} s — "
            f"{name.upper()}: tổng trễ thực hiện "
            f"{k['delay']['total']} s, chồng lấn 25L {len(blob['overlaps'])}, "
            f"vượt W_cross {k.get('n_exceed_w_cross', 0)}.")
        self._fill_events_table(self.one_run_table, blob["events"])

    # ── Views ────────────────────────────────────────────────────────────
    def _refresh_all_views(self):
        self._refresh_table()
        self._refresh_kpi()
        self._refresh_charts()
        self._refresh_des_dashboard()
        self._refresh_mc_dashboard()
        self._refresh_des_text()

    def _refresh_table(self):
        name = self.cmb_policy.currentText().lower()
        res = self.results.get(name)
        sched = res["schedule"] if res else None
        self.table.setRowCount(0)
        if sched is None:
            return
        self.table.setRowCount(len(sched))
        for r, (_, row) in enumerate(sched.iterrows()):
            for c, (key, _) in enumerate(TABLE_COLUMNS):
                val = row.get(key)
                if pd.isna(val):
                    text = "–"
                elif isinstance(val, float):
                    text = f"{val:.1f}"
                else:
                    text = str(val)
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()

    def _refresh_kpi(self):
        lines = []
        for name in ("fcfs", "milp"):
            res = self.results.get(name)
            if not res:
                continue
            lines.append(f"── {name.upper()} " + "─" * 40)
            if not res.get("kpis"):
                lines.append(f"  Trạng thái: {res['status']} — không có lịch "
                             f"({res.get('infeasible_reason') or ''})")
                continue
            k = res["kpis"]
            d = k["delay"]
            lines.append(f"  Độ trễ (s): tổng {d['total']}, trung bình "
                         f"{d['mean']}, lớn nhất {d['max']}, P95 {d['p95']}")
            cw = k.get("crossing_wait")
            if cw:
                lines.append(f"  Chờ cắt 25L (s): tổng {cw['total']}, "
                             f"lớn nhất {cw['max']}  |  vượt W_cross: "
                             f"{k.get('n_exceed_w_cross', 0)}")
            lines.append(f"  Vi phạm kiểm chứng (verify): "
                         f"{len(res['violations'] or [])}")
            if res.get("solver_summary"):
                s = res["solver_summary"]
                lines.append(f"  CBC: {s['cbc_result_line']}  |  trạng thái: "
                             f"{s['status']}  |  thời gian giải: "
                             f"{s['solve_time']} s")
                lines.append(f"  MIP gap: {s['mip_gap_text']}  |  số biến: "
                             f"{s['n_variables']}  |  số ràng buộc: "
                             f"{s['n_constraints']}")
            else:
                lines.append(f"  Thời gian giải: {res['solve_time']} s")
            lines.append(f"  Objective (3.1): {res['objective']}")
        comp = (ca.comparison_kpis(self.results["fcfs"], self.results["milp"])
                if ("fcfs" in self.results and "milp" in self.results) else None)
        if comp:
            lines.append("── SO SÁNH " + "─" * 40)
            lines.append(f"  Tổng trễ FCFS {comp['fcfs_total_delay']} s → "
                         f"MILP {comp['milp_total_delay']} s")
            lines.append(f"  Mức giảm độ trễ: {comp['delay_reduction_s']} s "
                         f"({comp['delay_reduction_pct']} %)")
            if "objective_reduction_pct" in comp:
                lines.append(f"  Mức giảm objective: "
                             f"{comp['objective_reduction_pct']} %")
        self.txt_kpi.setPlainText("\n".join(lines) if lines
                                  else "Chưa có kết quả lập lịch.")

    def _refresh_charts(self):
        fc = self.results.get("fcfs", {}).get("schedule")
        mi = self.results.get("milp", {}).get("schedule")
        fk = self.results.get("fcfs", {}).get("kpis")
        mk = self.results.get("milp", {}).get("kpis")
        self._set_canvas_figure(self.gantt_canvas, build_gantt_figure(fc, mi))
        self._set_canvas_figure(self.kpi_canvas, build_kpi_figure(fk, mk))

    def _set_canvas_figure(self, canvas: FigureCanvas, fig):
        canvas.figure.clear()
        canvas.figure = fig
        fig.set_canvas(canvas)
        canvas.draw_idle()

    # ── DES dashboard (sub-tab A) ────────────────────────────────────────
    def _metric_item(self, text, ok: bool | None = None):
        item = QTableWidgetItem(str(text))
        item.setTextAlignment(Qt.AlignCenter)
        if ok is True:
            item.setForeground(OK_COLOR)
        elif ok is False:
            item.setForeground(BAD_COLOR)
        return item

    def _refresh_des_dashboard(self):
        for col, name in enumerate(("fcfs", "milp")):
            d = (self.des_result or {}).get(name)
            for row, (key, _) in enumerate(DES_METRICS):
                if d is None:
                    self.des_metric_table.setItem(
                        row, col, self._metric_item("–"))
                    continue
                k = d["kpis"]
                if key == "reproduce":
                    ok = bool(d["reproduces_plan"])
                    item = self._metric_item("Đạt ✓" if ok else "Không đạt ✗",
                                             ok)
                elif key == "max_dev":
                    item = self._metric_item(f"{d['max_start_deviation_s']:.1f}")
                elif key == "overlaps":
                    n = len(d["overlaps"])
                    item = self._metric_item(f"{n} {'✓' if n == 0 else '✗'}",
                                             n == 0)
                elif key == "exceed":
                    n = int(k.get("n_exceed_w_cross", 0))
                    item = self._metric_item(f"{n} {'✓' if n == 0 else '✗'}",
                                             n == 0)
                else:
                    item = self._metric_item(f"{k['delay'][key]:.1f}")
                self.des_metric_table.setItem(row, col, item)
        self.des_metric_table.resizeColumnsToContents()
        self._refresh_des_events_table()

    def _fill_events_table(self, table: QTableWidget, frame: pd.DataFrame):
        frame = frame.sort_values("actual_start").reset_index(drop=True)
        table.setSortingEnabled(False)
        table.setRowCount(len(frame))
        for r, (_, row) in enumerate(frame.iterrows()):
            deviation = float(row["actual_start"]) - float(row["planned_start"])
            if row["operation"] == "ARR":
                has_cross = pd.notna(row.get("actual_crossing"))
                activity = ("Hạ cánh 25R + cắt ngang 25L" if has_cross
                            else "Hạ cánh 25R")
            else:
                activity = "Cất cánh 25L"
            values = {
                "flight_id": row["flight_id"],
                "operation": row["operation"],
                "planned_start": f"{float(row['planned_start']):.1f}",
                "actual_start": f"{float(row['actual_start']):.1f}",
                "deviation": f"{deviation:.1f}",
                "crossing_wait_actual": (
                    f"{float(row['crossing_wait_actual']):.1f}"
                    if pd.notna(row.get("crossing_wait_actual")) else "–"),
                "activity": activity,
            }
            for c, (key, _) in enumerate(DES_EVENT_COLUMNS):
                item = QTableWidgetItem(values[key])
                item.setTextAlignment(Qt.AlignCenter)
                if key == "deviation" and abs(deviation) > 0.5:
                    item.setForeground(BAD_COLOR)
                table.setItem(r, c, item)
        table.resizeColumnsToContents()

    def _refresh_des_events_table(self):
        name = self.cmb_des_events.currentText().lower()
        d = (self.des_result or {}).get(name)
        if d is None:
            self.des_events_table.setRowCount(0)
            return
        self._fill_events_table(self.des_events_table, d["events"])

    # ── Monte Carlo dashboard (sub-tab B) ────────────────────────────────
    def _refresh_mc_dashboard(self):
        m = self.mc_result
        p = (m or {}).get("paired")
        if not m or not p:
            for lbl in self.mc_cards.values():
                lbl.setText("–")
            self.mc_table.setRowCount(0)
            self._set_canvas_figure(self.mc_box_canvas,
                                    build_mc_box_figure(None))
            self._set_canvas_figure(self.mc_diff_canvas,
                                    build_mc_diff_figure(None, None))
            return
        n = int(m["n_reps"])
        self.mc_cards["fcfs_mean"].setText(f"{p['fcfs_total_mean']:.1f} s")
        self.mc_cards["milp_mean"].setText(f"{p['milp_total_mean']:.1f} s")
        self.mc_cards["diff"].setText(f"{p['diff_mean']:.1f} s")
        self.mc_cards["reduction"].setText(
            f"{p['reduction_pct']} %" if p["reduction_pct"] is not None else "–")
        ci_low = float(p["diff_mean"]) - float(p["diff_ci95_half"])
        ci_high = float(p["diff_mean"]) + float(p["diff_ci95_half"])
        self.mc_cards["ci"].setText(
            f"[{ci_low:.1f}; {ci_high:.1f}] s\n"
            f"(±{p['diff_ci95_half']:.1f} s)")
        self.mc_cards["better"].setText(f"{p['milp_better_in_reps']}/{n}")
        self.mc_cards["fcfs_better"].setText(
            f"{p.get('fcfs_better_in_reps', 0)}/{n}")
        self.mc_cards["ties"].setText(str(p.get("ties_in_reps", 0)))
        self.mc_cards["overlaps"].setText(str(p["overlaps_total"]))
        self.mc_cards["exceed"].setText(str(p["exceed_w_cross_total"]))
        for key, good_when_zero in (("overlaps", True), ("exceed", True)):
            val = p["overlaps_total"] if key == "overlaps" else p["exceed_w_cross_total"]
            color = "#1e7d32" if val == 0 else "#c62828"
            self.mc_cards[key].setStyleSheet(
                f"border: none; color: {color};")

        per = m["per_rep"]
        self._set_canvas_figure(self.mc_box_canvas, build_mc_box_figure(per))
        self._set_canvas_figure(self.mc_diff_canvas,
                                build_mc_diff_figure(per, p))

        self.mc_table.setSortingEnabled(False)
        self.mc_table.setRowCount(len(per))
        for r, (_, row) in enumerate(per.iterrows()):
            f = float(row["fcfs_total_delay"])
            mi = float(row["milp_total_delay"])
            diff = f - mi
            better = ("MILP" if diff > 0 else
                      ("FCFS" if diff < 0 else "Hòa"))
            # The stored CSV retains the zero-based rep index for exact
            # reproducibility; the GUI presents the natural 1..N numbering.
            for c, val in enumerate([int(row["rep"]) + 1, f, mi, diff]):
                item = QTableWidgetItem()
                item.setData(Qt.DisplayRole, val)   # numeric sorting
                item.setTextAlignment(Qt.AlignCenter)
                self.mc_table.setItem(r, c, item)
            item = QTableWidgetItem(better)
            item.setTextAlignment(Qt.AlignCenter)
            item.setForeground(OK_COLOR if better == "MILP"
                               else (BAD_COLOR if better == "FCFS"
                                     else QColor("#555555")))
            self.mc_table.setItem(r, 4, item)
        self.mc_table.setSortingEnabled(True)
        self.mc_table.resizeColumnsToContents()

    def _export_mc_csv(self):
        if self.mc_result is None:
            QMessageBox.warning(self, "Chưa có Monte Carlo",
                                "Hãy chạy Monte Carlo trước.")
            return
        self.results_dir.mkdir(parents=True, exist_ok=True)
        path = self.results_dir / "monte_carlo_paired.csv"
        self.mc_result["per_rep"].to_csv(path, index=False,
                                         encoding="utf-8-sig")
        QMessageBox.information(self, "Đã xuất", f"Đã ghi {path}")

    def _export_mc_png(self):
        if self.mc_result is None:
            QMessageBox.warning(self, "Chưa có Monte Carlo",
                                "Hãy chạy Monte Carlo trước.")
            return
        self.results_dir.mkdir(parents=True, exist_ok=True)
        per = self.mc_result["per_rep"]
        p = self.mc_result.get("paired")
        p1 = self.results_dir / "bieu_do_mc_phan_bo.png"
        p2 = self.results_dir / "bieu_do_mc_chenh_lech.png"
        build_mc_box_figure(per).savefig(p1, dpi=160, bbox_inches="tight")
        build_mc_diff_figure(per, p).savefig(p2, dpi=160, bbox_inches="tight")
        QMessageBox.information(self, "Đã xuất",
                                f"Đã ghi {p1.name} và {p2.name}\n"
                                f"Thư mục: {self.results_dir}")

    def _refresh_des_text(self):
        lines = []
        if self.des_result:
            lines.append("═══ DES KIỂM CHỨNG KHÔNG NHIỄU ═══")
            for name, d in self.des_result.items():
                k = d["kpis"]
                lines.append(f"── {name.upper()}")
                lines.append(f"  Tái hiện đúng lịch kế hoạch: "
                             f"{'CÓ' if d['reproduces_plan'] else 'KHÔNG'} "
                             f"(độ lệch lớn nhất {d['max_start_deviation_s']} s)")
                lines.append(f"  Chồng lấn 25L: {len(d['overlaps'])}  |  "
                             f"Vượt W_cross: {k.get('n_exceed_w_cross', 0)}")
                dd = k["delay"]
                lines.append(f"  Độ trễ thực thi (s): tổng {dd['total']}, "
                             f"TB {dd['mean']}, max {dd['max']}, P95 {dd['p95']}")
            lines.append("")
        if self.mc_result:
            m = self.mc_result
            lines.append("═══ MONTE CARLO CÓ NHIỄU ═══")
            lines.append(f"  Số lặp: {m['n_reps']}  |  σ ETA: {m['eta_sigma']} s"
                         f"  |  seed gốc: {m['base_seed']}")
            lines.append(f"  Cùng seed / noise map cho FCFS và MILP (ghép cặp).")
            lines.append(f"  Phương pháp CI: {m['ci_method']}")
            p = m.get("paired")
            if p:
                ci_low = p["diff_mean"] - p["diff_ci95_half"]
                ci_high = p["diff_mean"] + p["diff_ci95_half"]
                lines.append(f"  Tổng trễ trung bình: FCFS {p['fcfs_total_mean']} s"
                             f"  |  MILP {p['milp_total_mean']} s")
                lines.append(f"  Chênh lệch ghép cặp (FCFS − MILP): "
                             f"{p['diff_mean']} ± {p['diff_ci95_half']} s "
                             f"(KTC 95% của trung bình: "
                             f"[{ci_low:.1f}; {ci_high:.1f}] s, "
                             f"t = {p['t_critical']})")
                lines.append(f"  Mức giảm: {p['reduction_pct']} %  |  MILP tốt hơn"
                             f" ở {p['milp_better_in_reps']}/{m['n_reps']} lần; "
                             f"FCFS tốt hơn {p.get('fcfs_better_in_reps', 0)}/"
                             f"{m['n_reps']}; hòa {p.get('ties_in_reps', 0)}")
                lines.append(f"  Chồng lấn 25L (tổng mọi lần lặp): "
                             f"{p['overlaps_total']}  |  Vượt W_cross: "
                             f"{p['exceed_w_cross_total']}")
            lines.append(f"  Kết quả từng lần lặp: monte_carlo_paired.csv "
                         f"trong thư mục kết quả.")
        self.txt_des.setPlainText("\n".join(lines) if lines
                                  else "Chưa chạy DES/Monte Carlo.")

    # ── Export ───────────────────────────────────────────────────────────
    def _choose_results_dir(self):
        path = QFileDialog.getExistingDirectory(
            self, "Chọn thư mục kết quả", str(self.results_dir))
        if path:
            self.results_dir = Path(path)
            self.lbl_dir.setText(str(self.results_dir))

    def _export_all(self):
        if not self.results:
            QMessageBox.warning(self, "Chưa có kết quả", "Hãy lập lịch trước.")
            return
        out = self.results_dir
        out.mkdir(parents=True, exist_ok=True)
        written = []
        for name in ("fcfs", "milp"):
            res = self.results.get(name)
            if res and res.get("schedule") is not None:
                p = out / f"lich_{name}.csv"
                ca.export_schedule_csv(res["schedule"], p)
                written.append(p.name)
        comp = ca.comparison_kpis(self.results.get("fcfs", {}),
                                  self.results.get("milp", {})) \
            if ("fcfs" in self.results and "milp" in self.results) else None
        ca.export_kpis(self.results.get("fcfs"), self.results.get("milp"),
                       comp, self.des_result,
                       out / "kpi.json", out / "kpi.csv")
        written += ["kpi.json", "kpi.csv"]
        if self.mc_result is not None:
            p = out / "monte_carlo_paired.csv"
            self.mc_result["per_rep"].to_csv(p, index=False, encoding="utf-8-sig")
            written.append(p.name)
        QMessageBox.information(self, "Đã xuất",
                                "Đã ghi: " + ", ".join(written)
                                + f"\nThư mục: {out}")

    def _export_png(self):
        if not self.results:
            QMessageBox.warning(self, "Chưa có kết quả", "Hãy lập lịch trước.")
            return
        out = self.results_dir
        out.mkdir(parents=True, exist_ok=True)
        fc = self.results.get("fcfs", {}).get("schedule")
        mi = self.results.get("milp", {}).get("schedule")
        fk = self.results.get("fcfs", {}).get("kpis")
        mk = self.results.get("milp", {}).get("kpis")
        p1 = out / "bieu_do_gantt.png"
        p2 = out / "bieu_do_kpi.png"
        build_gantt_figure(fc, mi).savefig(p1, dpi=160, bbox_inches="tight")
        build_kpi_figure(fk, mk).savefig(p2, dpi=160, bbox_inches="tight")
        QMessageBox.information(self, "Đã xuất",
                                f"Đã ghi {p1.name} và {p2.name}\nThư mục: {out}")
