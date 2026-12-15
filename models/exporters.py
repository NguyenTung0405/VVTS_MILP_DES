"""
Phase 2D.3 result exporters.

Exports are best-effort per file group: one failed file is recorded in the
manifest without deleting previously created outputs.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from models.plotting import (
    plot_metric_distribution,
    plot_metric_with_ci,
    plot_paired_policy_delta,
    plot_policy_comparison,
    plot_rolling_timeline,
    plot_schedule_gantt,
)
from models.reporting import (
    ReportingTables,
    build_reporting_tables,
    json_safe,
    serialize_table,
)


CSV_TABLES = {
    "policy_metrics": "policy_metrics.csv",
    "planned_schedules": "planned_schedules.csv",
    "actual_schedules": "actual_schedules.csv",
    "epoch_log": "epoch_log.csv",
    "boundary_log": "boundary_log.csv",
    "solver_log": "solver_log.csv",
    "violations": "violations.csv",
    "monte_carlo_raw": "monte_carlo_raw.csv",
    "monte_carlo_summary": "monte_carlo_summary.csv",
    "paired_results": "paired_results.csv",
    "paired_summary": "paired_summary.csv",
    "failures": "failures.csv",
    "disturbances": "disturbances.csv",
    "input_flights": "input_flights.csv",
    "scenario_metadata": "scenario_metadata.csv",
}

EXCEL_SHEETS = {
    "input_flights": "Input_Data",
    "scenario_metadata": "Scenario_Metadata",
    "disturbances": "Disturbances",
    "policy_metrics": "PolicyMetrics",
    "planned_schedules": "PlannedSchedule",
    "actual_schedules": "ActualSchedule",
    "epoch_log": "EpochLog",
    "boundary_log": "BoundaryLog",
    "solver_log": "SolverLog",
    "violations": "Violations",
    "monte_carlo_raw": "MCRaw",
    "monte_carlo_summary": "MCSummary",
    "paired_summary": "PairedSummary",
    "failures": "Failures",
    "metadata": "Metadata",
}


@dataclass
class ExportManifest:
    success: bool
    output_dir: str
    created_files: list[str] = field(default_factory=list)
    failed_files: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    wall_time: float = 0.0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _as_tables(result: Any) -> ReportingTables:
    if isinstance(result, ReportingTables):
        return result
    class_name = result.__class__.__name__
    if class_name == "ExperimentResult":
        return build_reporting_tables(experiment_result=result)
    if class_name == "MonteCarloResult":
        return build_reporting_tables(monte_carlo_result=result)
    if class_name == "ClosedLoopResult":
        return build_reporting_tables(closed_loop_result=result)
    raise TypeError(f"Unsupported result type for export: {class_name}")


def _record_failure(manifest: ExportManifest, path: Path | str, error: Exception) -> None:
    manifest.failed_files.append({
        "path": str(path),
        "error_type": type(error).__name__,
        "message": str(error),
    })


def _write_csv_tables(tables: ReportingTables, output_dir: Path, manifest: ExportManifest) -> None:
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for table_name, file_name in CSV_TABLES.items():
        df = getattr(tables, table_name)
        path = tables_dir / file_name
        try:
            serialize_table(df).to_csv(path, index=False, encoding="utf-8-sig")
            manifest.created_files.append(str(path))
        except Exception as exc:
            _record_failure(manifest, path, exc)
    input_path = output_dir / "input_dataset.csv"
    try:
        serialize_table(tables.input_flights).to_csv(input_path, index=False, encoding="utf-8-sig")
        manifest.created_files.append(str(input_path))
    except Exception as exc:
        _record_failure(manifest, input_path, exc)


def _autofit_worksheet(ws) -> None:
    ws.freeze_panes = "A2"
    if ws.max_row >= 1 and ws.max_column >= 1:
        ws.auto_filter.ref = ws.dimensions
    for column_cells in ws.columns:
        letter = column_cells[0].column_letter
        max_len = 8
        for cell in column_cells[:80]:
            if cell.value is not None:
                max_len = max(max_len, min(40, len(str(cell.value)) + 2))
        ws.column_dimensions[letter].width = max_len


def _write_excel(tables: ReportingTables, output_dir: Path, manifest: ExportManifest) -> None:
    path = output_dir / "VVTS_MILP_DES_Results.xlsx"
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for table_name, sheet_name in EXCEL_SHEETS.items():
                df = getattr(tables, table_name)
                if len(df) == 0 and table_name not in {"metadata", "failures", "violations"}:
                    continue
                serialize_table(df).to_excel(writer, sheet_name=sheet_name[:31], index=False)
            if "InputFlights" not in writer.book.sheetnames:
                serialize_table(tables.input_flights).to_excel(writer, sheet_name="InputFlights", index=False)
            for ws in writer.book.worksheets:
                _autofit_worksheet(ws)
        manifest.created_files.append(str(path))
    except Exception as exc:
        _record_failure(manifest, path, exc)


def _first_policy_name(df: pd.DataFrame) -> str:
    if df is not None and len(df) and "policy" in df.columns:
        return str(df["policy"].dropna().iloc[0])
    return "schedule"


def _write_pngs(
    tables: ReportingTables,
    output_dir: Path,
    manifest: ExportManifest,
    selected_metrics: list[str],
) -> None:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metric = selected_metrics[0] if selected_metrics else "mean_delay"

    figure_jobs = []
    if len(tables.actual_schedules):
        policy = _first_policy_name(tables.actual_schedules)
        planned = tables.planned_schedules
        actual = tables.actual_schedules
        figure_jobs.append((f"gantt_{policy}.png", lambda: plot_schedule_gantt(planned, actual, policy)))
    metric_source = tables.policy_metrics if len(tables.policy_metrics) else tables.monte_carlo_raw
    if len(metric_source):
        figure_jobs.append((f"policy_{metric}.png", lambda: plot_policy_comparison(metric_source, metric)))
    if len(tables.monte_carlo_raw):
        figure_jobs.append((f"distribution_{metric}.png", lambda: plot_metric_distribution(tables.monte_carlo_raw, metric)))
    if len(tables.monte_carlo_summary):
        figure_jobs.append((f"ci_{metric}.png", lambda: plot_metric_with_ci(tables.monte_carlo_summary, metric)))
    if len(tables.paired_summary):
        figure_jobs.append((f"paired_delta_{metric}.png", lambda: plot_paired_policy_delta(tables.paired_summary, metric)))
    if len(tables.epoch_log):
        figure_jobs.append(("rolling_timeline.png", lambda: plot_rolling_timeline(tables.epoch_log)))

    for file_name, factory in figure_jobs:
        path = figures_dir / file_name
        try:
            fig = factory()
            fig.savefig(path, dpi=150, bbox_inches="tight")
            manifest.created_files.append(str(path))
        except Exception as exc:
            _record_failure(manifest, path, exc)


def _write_json(tables: ReportingTables, output_dir: Path, manifest: ExportManifest) -> None:
    json_dir = output_dir / "json"
    json_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "run_metadata.json": tables.metadata.to_dict(orient="records"),
        "scenario_metadata.json": tables.scenario_metadata.to_dict(orient="records"),
        "epoch_log.json": tables.epoch_log.to_dict(orient="records"),
        "boundary_snapshots.json": tables.boundary_log.to_dict(orient="records"),
        "violations.json": tables.violations.to_dict(orient="records"),
    }
    for file_name, payload in payloads.items():
        path = json_dir / file_name
        try:
            path.write_text(
                json.dumps(json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            manifest.created_files.append(str(path))
        except Exception as exc:
            _record_failure(manifest, path, exc)
    top_level_metadata = output_dir / "scenario_metadata.json"
    try:
        top_level_metadata.write_text(
            json.dumps(json_safe(tables.scenario_metadata.to_dict(orient="records")), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        manifest.created_files.append(str(top_level_metadata))
    except Exception as exc:
        _record_failure(manifest, top_level_metadata, exc)


def _manifest_metadata(tables: ReportingTables) -> dict:
    raw = tables.monte_carlo_raw
    policy_metrics = tables.policy_metrics
    actual = tables.actual_schedules
    metadata = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_size": int(len(tables.input_flights)) if len(tables.input_flights) else None,
        "n_flights": int(len(tables.input_flights)) if len(tables.input_flights) else int(actual["flight_id"].nunique()) if len(actual) else None,
        "policies": sorted(raw["policy"].dropna().unique().tolist()) if len(raw) and "policy" in raw else sorted(policy_metrics["policy"].dropna().unique().tolist()) if len(policy_metrics) and "policy" in policy_metrics else [],
        "noise_profiles": sorted(raw["noise_profile"].dropna().unique().tolist()) if len(raw) and "noise_profile" in raw else [],
        "seeds": sorted(int(x) for x in raw["seed"].dropna().unique()) if len(raw) and "seed" in raw else [],
        "solver": "CBC/PuLP",
        "solver_status_summary": {},
        "n_runs": int(len(raw)) if len(raw) else int(len(policy_metrics)),
        "n_success": int(raw["success"].sum()) if len(raw) and "success" in raw else int(policy_metrics["success"].sum()) if len(policy_metrics) and "success" in policy_metrics else None,
        "n_failed": int((~raw["success"]).sum()) if len(raw) and "success" in raw else int((~policy_metrics["success"]).sum()) if len(policy_metrics) and "success" in policy_metrics else None,
        "violation_count": int(raw["violation_count"].sum()) if len(raw) and "violation_count" in raw else int(policy_metrics["violation_count"].sum()) if len(policy_metrics) and "violation_count" in policy_metrics else 0,
    }
    scenario = {}
    if len(tables.scenario_metadata):
        scenario = {
            str(row["key"]): row["value"]
            for _, row in tables.scenario_metadata.iterrows()
        }
    for key in ("scenario_id", "scenario_version", "dataset_seed", "dataset_fingerprint"):
        if key in scenario:
            metadata[key] = scenario[key]
    if len(raw) and "dataset_fingerprint" in raw:
        fingerprints = sorted(str(v) for v in raw["dataset_fingerprint"].dropna().unique())
        metadata["dataset_fingerprints"] = fingerprints
    elif len(policy_metrics) and "dataset_fingerprint" in policy_metrics:
        fingerprints = sorted(str(v) for v in policy_metrics["dataset_fingerprint"].dropna().unique())
        metadata["dataset_fingerprints"] = fingerprints
    if len(tables.solver_log) and "solver_status" in tables.solver_log:
        metadata["solver_status_summary"] = tables.solver_log["solver_status"].value_counts(dropna=False).to_dict()
    if len(tables.epoch_log):
        first = tables.epoch_log.iloc[0]
        metadata["rolling_step"] = float(first["next_epoch"] - first["current_time"])
        metadata["freeze_horizon"] = float(first["freeze_end"] - first["current_time"])
        metadata["lookahead_horizon"] = float(first["lookahead_end"] - first["current_time"])
    return json_safe(metadata)


def export_result_bundle(
    result: Any,
    output_dir: str | Path,
    export_csv: bool = True,
    export_excel: bool = True,
    export_png: bool = True,
    export_json: bool = True,
    selected_metrics: list[str] | None = None,
) -> ExportManifest:
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tables = _as_tables(result)
    manifest = ExportManifest(
        success=True,
        output_dir=str(output),
        started_at=started_at,
        metadata=_manifest_metadata(tables),
    )
    metrics = selected_metrics or ["mean_delay"]

    if export_csv:
        _write_csv_tables(tables, output, manifest)
    if export_excel:
        _write_excel(tables, output, manifest)
    if export_png:
        _write_pngs(tables, output, manifest, metrics)
    if export_json:
        _write_json(tables, output, manifest)

    manifest.success = len(manifest.failed_files) == 0
    manifest.finished_at = datetime.now(timezone.utc).isoformat()
    manifest.wall_time = round(time.perf_counter() - started, 3)

    manifest_path = output / "export_manifest.json"
    try:
        manifest_path.write_text(
            json.dumps(json_safe(manifest.to_dict()), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        manifest.created_files.append(str(manifest_path))
        manifest_path.write_text(
            json.dumps(json_safe(manifest.to_dict()), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    except Exception as exc:
        _record_failure(manifest, manifest_path, exc)
        manifest.success = False
    return manifest
