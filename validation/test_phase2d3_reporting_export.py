"""
Phase 2D.3 acceptance tests: reporting tables, figures and export bundle.

No GUI, PySide6, PyInstaller or Streamlit integration is introduced here.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import models.exporters as exporters
from models.exporters import export_result_bundle
from models.experiment_runner import RollingConfig, run_monte_carlo, run_single_experiment
from models.plotting import (
    plot_metric_distribution,
    plot_metric_with_ci,
    plot_paired_policy_delta,
    plot_policy_comparison,
    plot_rolling_timeline,
    plot_schedule_gantt,
)
from models.reporting import ReportingTables, build_reporting_tables, serialize_table
from validation.test_phase2c3_scaling import _hundred_case
from validation.test_phase2c_disturbance import _twenty_case
from validation.test_phase2d2_monte_carlo import POLICIES, _small_config


def _experiment():
    return run_single_experiment(
        _twenty_case(),
        POLICIES,
        "medium",
        seed=123,
        rolling_config=_small_config(),
    )


def _small_mc():
    return run_monte_carlo(
        _twenty_case(),
        POLICIES,
        ["zero", "medium"],
        n_replications=2,
        base_seed=20,
        rolling_config=_small_config(),
        dataset="twenty",
    )


def test_01_reporting_table_schemas_and_delay():
    result = _experiment()
    tables = build_reporting_tables(experiment_result=result)

    assert isinstance(tables, ReportingTables)
    for name, df in tables.as_dict().items():
        assert isinstance(df, pd.DataFrame), name
    assert len(tables.input_flights) == 20
    assert set(tables.disturbances["flight_id"]) == set(tables.input_flights["id"])
    assert {"flight_id", "policy", "planned_start", "actual_start", "delay", "status"}.issubset(tables.actual_schedules.columns)

    row = tables.actual_schedules.dropna(subset=["actual_start"]).iloc[0]
    assert row["delay"] == round(max(0.0, row["actual_start"] - row["target_time"]), 3)
    serialized = serialize_table(tables.epoch_log)
    if len(serialized):
        assert isinstance(serialized.iloc[0]["executed_ids"], str)


def test_02_plot_functions_return_figure():
    exp = _experiment()
    mc = _small_mc()
    tables = build_reporting_tables(experiment_result=exp, monte_carlo_result=mc)

    figs = [
        plot_schedule_gantt(tables.planned_schedules, tables.actual_schedules, "all"),
        plot_policy_comparison(tables.policy_metrics, metric="mean_delay"),
        plot_metric_distribution(tables.monte_carlo_raw, metric="mean_delay"),
        plot_metric_with_ci(tables.monte_carlo_summary, metric="mean_delay"),
        plot_paired_policy_delta(tables.paired_summary, metric="mean_delay"),
        plot_rolling_timeline(tables.epoch_log),
    ]
    for fig in figs:
        assert isinstance(fig, matplotlib.figure.Figure)


def test_03_gantt_integrity_and_png_save(tmp_path):
    tables = build_reporting_tables(experiment_result=_experiment())
    fig = plot_schedule_gantt(tables.planned_schedules, tables.actual_schedules, "medium")
    path = tmp_path / "gantt.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")

    assert path.exists()
    assert path.stat().st_size > 0
    labels = [tick.get_text() for tick in fig.axes[0].get_yticklabels()]
    assert any("25R" in label for label in labels)
    assert any("25L" in label for label in labels)
    legend_labels = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert {"Planned", "Actual"}.issubset(set(legend_labels))


def test_04_kpi_ci_and_missing_metric_error():
    tables = build_reporting_tables(monte_carlo_result=_small_mc())
    ci_fig = plot_metric_with_ci(tables.monte_carlo_summary, "mean_delay")
    policy_fig = plot_policy_comparison(tables.monte_carlo_raw, "mean_delay")

    assert isinstance(ci_fig, matplotlib.figure.Figure)
    assert isinstance(policy_fig, matplotlib.figure.Figure)
    try:
        plot_metric_with_ci(tables.monte_carlo_summary, "not_a_metric")
    except ValueError as exc:
        assert "not_a_metric" in str(exc)
    else:
        raise AssertionError("missing metric did not raise ValueError")


def test_05_paired_delta_semantics():
    paired = pd.DataFrame([
        {"dataset": "x", "noise_profile": "n", "comparison_policy": "better", "metric": "mean_delay", "mean_delta": -5.0},
        {"dataset": "x", "noise_profile": "n", "comparison_policy": "worse", "metric": "mean_delay", "mean_delta": 7.0},
    ])
    fig = plot_paired_policy_delta(paired, metric="mean_delay", baseline="fcfs")

    assert isinstance(fig, matplotlib.figure.Figure)
    assert "comparison - fcfs" in fig.axes[0].get_ylabel()
    assert "Delta < 0" in fig.axes[0].get_title()


def test_06_csv_export_utf8_and_row_counts(tmp_path):
    tables = build_reporting_tables(experiment_result=_experiment())
    manifest = export_result_bundle(
        tables,
        tmp_path,
        export_csv=True,
        export_excel=False,
        export_png=False,
        export_json=False,
    )
    path = tmp_path / "tables" / "actual_schedules.csv"
    reread = pd.read_csv(path, encoding="utf-8-sig")

    assert manifest.success
    assert path.exists()
    assert len(reread) == len(tables.actual_schedules)


def test_07_excel_export_workbook(tmp_path):
    tables = build_reporting_tables(experiment_result=_experiment())
    manifest = export_result_bundle(
        tables,
        tmp_path,
        export_csv=False,
        export_excel=True,
        export_png=False,
        export_json=False,
    )
    path = tmp_path / "VVTS_MILP_DES_Results.xlsx"
    workbook = load_workbook(path, read_only=True)

    assert manifest.success
    assert path.exists()
    for sheet in ["InputFlights", "Disturbances", "PolicyMetrics", "ActualSchedule", "Metadata"]:
        assert sheet in workbook.sheetnames
    assert workbook["ActualSchedule"].max_row == len(tables.actual_schedules) + 1


def test_08_json_export_parseable(tmp_path):
    tables = build_reporting_tables(experiment_result=_experiment())
    manifest = export_result_bundle(
        tables,
        tmp_path,
        export_csv=False,
        export_excel=False,
        export_png=False,
        export_json=True,
    )
    for name in ["run_metadata.json", "epoch_log.json", "boundary_snapshots.json", "violations.json"]:
        payload = json.loads((tmp_path / "json" / name).read_text(encoding="utf-8"))
        assert isinstance(payload, list)
    manifest_payload = json.loads((tmp_path / "export_manifest.json").read_text(encoding="utf-8"))

    assert manifest.success
    assert "created_files" in manifest_payload


def test_09_partial_export_failure(monkeypatch, tmp_path):
    tables = build_reporting_tables(experiment_result=_experiment())

    def fail_plot(*args, **kwargs):
        raise RuntimeError("mock png failure")

    monkeypatch.setattr(exporters, "plot_policy_comparison", fail_plot)
    manifest = export_result_bundle(
        tables,
        tmp_path,
        export_csv=True,
        export_excel=False,
        export_png=True,
        export_json=True,
    )

    assert not manifest.success
    assert manifest.failed_files
    assert (tmp_path / "tables" / "policy_metrics.csv").exists()
    assert (tmp_path / "json" / "run_metadata.json").exists()


def test_10_end_to_end_20_flights_export(tmp_path):
    result = _experiment()
    tables = build_reporting_tables(experiment_result=result)
    manifest = export_result_bundle(tables, tmp_path, selected_metrics=["mean_delay"])

    assert manifest.success, manifest.failed_files
    assert len(tables.policy_metrics) == 4
    assert (tmp_path / "tables" / "policy_metrics.csv").exists()
    assert (tmp_path / "VVTS_MILP_DES_Results.xlsx").exists()
    assert any(Path(path).suffix == ".png" for path in manifest.created_files)
    assert (tmp_path / "export_manifest.json").exists()


def test_11_monte_carlo_smoke_export(tmp_path):
    mc = _small_mc()
    tables = build_reporting_tables(monte_carlo_result=mc)
    manifest = export_result_bundle(tables, tmp_path, selected_metrics=["mean_delay"])

    assert manifest.success, manifest.failed_files
    assert len(tables.monte_carlo_raw) == 16
    assert len(tables.monte_carlo_summary) > 0
    assert len(tables.paired_summary) > 0
    assert (tmp_path / "tables" / "monte_carlo_raw.csv").exists()
    assert (tmp_path / "tables" / "paired_summary.csv").exists()


def test_12_100_flight_schedule_rendering(tmp_path):
    result = run_single_experiment(
        _hundred_case(),
        ["milp_rolling"],
        "zero",
        seed=1,
        rolling_config=RollingConfig(
            freeze_horizon=100,
            lookahead_horizon=600,
            rolling_step=120,
            time_limit=1,
            max_epochs=140,
        ),
    )
    tables = build_reporting_tables(experiment_result=result)
    fig = plot_schedule_gantt(tables.planned_schedules, tables.actual_schedules, "milp_rolling")
    path = tmp_path / "gantt_100.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")

    assert path.exists()
    assert path.stat().st_size > 0


def test_13_reporting_core_has_no_gui_imports_or_show_calls():
    for rel_path in ["models/reporting.py", "models/plotting.py", "models/exporters.py"]:
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+PySide6\b", text, flags=re.MULTILINE)
        assert not re.search(r"^\s*(from|import)\s+streamlit\b", text, flags=re.MULTILINE | re.IGNORECASE)
        assert "st.session_state" not in text
        assert "plt.show" not in text
