"""Entry point for the VVTS MILP-DES desktop application.

Modes:
    (no args)            start the GUI
    --self-test          headless acceptance check, writes
                         self_test_result.json, exit code 0/1
    --screenshot DIR     headless UI capture (offscreen render) used to
                         produce report screenshots
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _write_self_test_bootstrap_error() -> None:
    """Last-resort JSON writer when app.self_test itself cannot import."""
    import json
    import os

    base = (Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parent)
    candidates = [base / "ket_qua"]
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "VVTS_MILP_DES" / "ket_qua")
    report = {"passed": False, "checks": [], "phase": "bootstrap_error",
              "error": traceback.format_exc()}
    for out_dir in candidates:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            result_path = out_dir / "self_test_result.json"
            report["result_path"] = str(result_path)
            result_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False),
                encoding="utf-8")
            return
        except BaseException:
            continue


def _make_app(argv):
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    qapp = QApplication(argv)
    qapp.setFont(QFont("Segoe UI", 9))   # full Vietnamese glyph coverage
    return qapp


def _run_gui() -> int:
    from app.main_window import MainWindow

    qapp = _make_app(sys.argv)
    win = MainWindow()
    win.show()
    return qapp.exec()


def _run_screenshots(out_dir: Path) -> int:
    from PySide6.QtCore import Qt
    from app.main_window import MainWindow
    from app import core_adapter as ca

    qapp = _make_app(sys.argv)
    win = MainWindow()
    # Render fully off-screen but with the real Windows font database.
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    win.show()

    # Populate synchronously (no worker threads) for deterministic capture.
    df = win.data["df"]
    params = win._params()
    win.results = {"fcfs": ca.run_fcfs(df, params),
                   "milp": ca.run_milp(df, params)}
    scheds = {k: v["schedule"] for k, v in win.results.items()}
    win.des_result = ca.run_des_zero_noise(df, scheds, params)
    # Standard Monte Carlo configuration (100 reps, sigma 60 s, seed 12345).
    win.mc_result = ca.run_monte_carlo_paired(
        df, scheds, params, n_reps=100, eta_sigma=60.0, base_seed=12345)
    win.spin_one_rep.setRange(1, 100)
    win.spin_one_rep.setValue(1)
    win._refresh_all_views()
    one = ca.run_des_single_rep(df, scheds, params, seed=12345,
                                eta_sigma=60.0)
    win._on_one_rep_done(one)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    def grab(widget, name):
        qapp.processEvents()
        widget.grab().save(str(out_dir / f"{name}.png"))
        saved.append(name)

    win.tabs.setCurrentIndex(0)
    win.cmb_policy.setCurrentText("MILP")
    grab(win, "man_hinh_bang_lich")
    win.tabs.setCurrentIndex(1)
    grab(win, "man_hinh_kpi_so_sanh")
    win.tabs.setCurrentIndex(2)
    grab(win, "man_hinh_gantt")
    win.tabs.setCurrentIndex(3)
    win.des_tabs.setCurrentIndex(0)
    grab(win, "man_hinh_des_khong_nhieu")
    win.des_tabs.setCurrentIndex(1)
    grab(win, "man_hinh_mc_dashboard")
    grab(win.mc_table, "man_hinh_mc_bang_lap")
    grab(win.one_run_table, "man_hinh_mc_mot_lan_mo_phong")
    if sys.stdout is not None:   # None in a windowed (no-console) exe
        print(f"Saved {len(saved)} screenshots -> {out_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="VVTS_MILP_DES")
    ap.add_argument("--self-test", action="store_true",
                    help="chạy tự kiểm tra không cần giao diện")
    ap.add_argument("--screenshot", type=Path, default=None,
                    help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.self_test:
        # Headless: force Agg before ANY app import so Qt is never touched.
        import os
        os.environ["MPLBACKEND"] = "Agg"
        try:
            from app.self_test import main as st_main
            return st_main()
        except BaseException:
            _write_self_test_bootstrap_error()
            return 1
    if args.screenshot is not None:
        return _run_screenshots(args.screenshot)
    return _run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
