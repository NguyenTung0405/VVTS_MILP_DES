"""Headless self-test (``VVTS_MILP_DES.exe --self-test``).

Checks, without any GUI:
  - the packaged VVTS dataset loads with 50 flights = 24 ARR + 26 DEP;
  - FCFS objective = 1362, no verifier violations;
  - MILP objective = 841, CBC Optimal, MIP gap 0, no violations;
  - zero-noise DES replays both plans: 0 overlaps on 25L, 0 W_cross
    exceedances;
  - CSV and PNG export both work.

Writes self_test_result.json next to the executable and returns exit
code 0 (pass) / 1 (fail).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

EXPECTED = {"n": 50, "n_arr": 24, "n_dep": 26,
            "fcfs_objective": 1362.0, "milp_objective": 841.0}


def _default_output_dir() -> Path:
    """Return the result directory without importing any application code."""
    base = (Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parent.parent)
    return base / "ket_qua"


def _write_report(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "self_test_result.json"
    payload = dict(report)
    payload["result_path"] = str(result_path)
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    report["result_path"] = str(result_path)
    return result_path


def _write_report_with_fallback(report: dict, preferred_dir: Path) -> Path:
    """Persist a report even when the onedir folder is not writable."""
    candidates = [preferred_dir]
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        fallback = Path(local_app_data) / "VVTS_MILP_DES" / "ket_qua"
        if fallback != preferred_dir:
            candidates.append(fallback)

    write_errors = []
    for candidate in candidates:
        if write_errors:
            report["report_write_errors"] = list(write_errors)
        try:
            return _write_report(report, candidate)
        except BaseException:
            write_errors.append(
                f"{candidate}: {traceback.format_exc()}"
            )
    raise OSError("Không thể ghi self_test_result.json:\n" +
                  "\n".join(write_errors))


def _force_agg_backend() -> None:
    """Self-test is strictly headless: force Matplotlib onto Agg BEFORE
    app.charts is imported so no Qt backend (and no Qt at all) is ever
    initialised — in a windowed onedir exe a Qt backend lookup can hang."""
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg", force=True)


def _configure_self_test_solver_tmp() -> None:
    """Give PuLP/CBC a writable, space-free relative temp path.

    The validated core intentionally uses ``C:/tmp/pulp_cbc`` on Windows.
    A sandboxed/fresh onedir run may not be allowed to create children there.
    This override is local to the self-test process and does not alter the
    MILP model, solver options, parameters, or GUI runs.
    """
    base = (Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parent.parent)
    os.chdir(base)
    tmp_rel = Path("ket_qua") / "_pulp_tmp"
    tmp_rel.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_rel)
    os.environ["TEMP"] = str(tmp_rel)
    tempfile.tempdir = None

    # core_adapter has already imported this module; replace only its runtime
    # log/temp location for this headless acceptance process.
    from chapter3 import milp as milp_module
    milp_module._tmp = tmp_rel


def run_self_test(out_dir: Path | None = None) -> tuple[bool, dict]:
    out_dir = Path(out_dir) if out_dir is not None else _default_output_dir()
    started = time.perf_counter()
    report: dict = {"checks": [], "passed": False, "phase": "starting"}

    def checkpoint(phase: str) -> None:
        report["phase"] = phase
        report["elapsed_s"] = round(time.perf_counter() - started, 3)
        _write_report_with_fallback(report, out_dir)

    def check(name: str, ok: bool, detail=""):
        report["checks"].append({"name": name, "ok": bool(ok),
                                 "detail": str(detail)})
        return ok

    try:
        # Write an initial JSON before any optional/heavy import. If a frozen
        # process ever stalls, the last phase remains observable on disk.
        checkpoint("starting")
        # Keep every potentially failing import inside the reporting guard.
        _force_agg_backend()
        from app import core_adapter as ca
        from app.charts import build_gantt_figure, build_kpi_figure
        _configure_self_test_solver_tmp()
        checkpoint("imports_ready")

        out_dir.mkdir(parents=True, exist_ok=True)
        data = ca.load_default_data()
        df = data["df"]
        ok = True
        ok &= check("dataset_50_flights", data["n"] == EXPECTED["n"], data["n"])
        ok &= check("dataset_24_arr", data["n_arr"] == EXPECTED["n_arr"], data["n_arr"])
        ok &= check("dataset_26_dep", data["n_dep"] == EXPECTED["n_dep"], data["n_dep"])
        checkpoint("dataset_checked")

        params = ca.make_params()
        fcfs = ca.run_fcfs(df, params)
        ok &= check("fcfs_ok", fcfs["status"] == "fcfs_ok", fcfs["status"])
        ok &= check("fcfs_objective_1362",
                    fcfs["objective"] == EXPECTED["fcfs_objective"],
                    fcfs["objective"])
        ok &= check("fcfs_verify_empty", fcfs["violations"] == [],
                    fcfs["violations"])
        checkpoint("fcfs_checked")

        milp = ca.run_milp(df, params)
        s = milp["solver_summary"]
        ok &= check("milp_optimal", milp["status"] == "optimal", milp["status"])
        ok &= check("milp_objective_841",
                    milp["objective"] == EXPECTED["milp_objective"],
                    milp["objective"])
        ok &= check("milp_gap_zero", s["mip_gap"] == 0.0, s["mip_gap"])
        ok &= check("milp_verify_empty", milp["violations"] == [],
                    milp["violations"])
        ok &= check("milp_model_size",
                    s["n_variables"] == 1997 and s["n_constraints"] == 4324,
                    f"{s['n_variables']} vars / {s['n_constraints']} cons")
        checkpoint("milp_checked")

        schedules = {"fcfs": fcfs["schedule"], "milp": milp["schedule"]}
        des = ca.run_des_zero_noise(df, schedules, params)
        for name in ("fcfs", "milp"):
            d = des[name]
            ok &= check(f"des_{name}_no_25L_overlap", d["overlaps"] == [],
                        d["overlaps"])
            ok &= check(f"des_{name}_no_w_cross_exceed",
                        d["kpis"].get("n_exceed_w_cross", 0) == 0,
                        d["kpis"].get("n_exceed_w_cross"))
            ok &= check(f"des_{name}_reproduces_plan", d["reproduces_plan"],
                        f"max dev {d['max_start_deviation_s']}s")
        checkpoint("des_checked")

        csv_path = out_dir / "self_test_lich_milp.csv"
        ca.export_schedule_csv(milp["schedule"], csv_path)
        ok &= check("export_csv", csv_path.exists(), str(csv_path))

        png_path = out_dir / "self_test_gantt.png"
        build_gantt_figure(fcfs["schedule"], milp["schedule"]).savefig(png_path)
        png2_path = out_dir / "self_test_kpi.png"
        build_kpi_figure(fcfs["kpis"], milp["kpis"]).savefig(png2_path)
        ok &= check("export_png", png_path.exists() and png2_path.exists(),
                    f"{png_path.name}, {png2_path.name}")
        checkpoint("exports_checked")

        report["solver"] = {
            "cbc_result_line": s["cbc_result_line"],
            "solve_time_s": s["solve_time"],
            "mip_gap": s["mip_gap"],
        }
        report["passed"] = bool(ok)
        report["phase"] = "complete"
    except BaseException:
        report["failed_phase"] = report.get("phase")
        report["phase"] = "error"
        report["error"] = traceback.format_exc()
        report["passed"] = False

    report["elapsed_s"] = round(time.perf_counter() - started, 3)
    _write_report_with_fallback(report, out_dir)
    return report["passed"], report


def main() -> int:
    try:
        passed, report = run_self_test()
    except BaseException:
        # Last-resort guard: even a failure outside run_self_test's own
        # try/except must still land in self_test_result.json.
        report = {"passed": False, "checks": [],
                  "error": traceback.format_exc()}
        passed = False
        try:
            _write_report_with_fallback(report, _default_output_dir())
        except BaseException:
            # If both the application folder and LOCALAPPDATA are unwritable,
            # no process can guarantee a file; retain exit code 1 at least.
            pass
    if sys.stdout is not None:   # None in a windowed (no-console) exe
        # Keep console output safe on Windows shells still using cp1252.  The
        # JSON report written to disk remains UTF-8 with Vietnamese text; only
        # this diagnostic line escapes non-ASCII characters.
        print(json.dumps({k: v for k, v in report.items() if k != "checks"},
                         ensure_ascii=True))
        n_ok = sum(1 for c in report.get("checks", []) if c["ok"])
        print(f"self-test: {n_ok}/{len(report.get('checks', []))} checks "
              f"passed -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
