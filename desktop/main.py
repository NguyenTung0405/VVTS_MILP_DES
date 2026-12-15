"""Entry point for the desktop application and packaging smoke checks."""

from __future__ import annotations

import sys
from pathlib import Path

from desktop.diagnostics import write_startup_exception
from desktop.resources import resolve_cbc_path


def _run_self_check() -> int:
    cbc = resolve_cbc_path()
    if not cbc.ok:
        raise RuntimeError(cbc.error or "CBC resolution failed")
    import matplotlib
    import pandas
    import pulp
    import PySide6

    _ = (matplotlib.__version__, pandas.__version__, pulp.__version__, PySide6.__version__)
    return 0


def _run_packaging_smoke(output_dir: Path) -> int:
    from services.simulation_service import SimulationConfig, SimulationService

    service = SimulationService()
    config = SimulationConfig(
        dataset_mode="sample",
        n_flights=20,
        policies=["fcfs", "cps3", "milp_one_shot", "milp_rolling"],
        noise_profiles=["medium"],
        seed=2468,
        run_mode="single_experiment",
    ).validate()
    result = service.run_from_config(config)
    manifest = service.export_results(result, output_dir, {})
    if not manifest.created_files:
        raise RuntimeError("Packaging smoke export produced no files")
    return 0


def _run_packaging_smoke_witness(output_dir: Path) -> int:
    from services.simulation_service import SimulationConfig, SimulationService
    from models.scenario_generator import validate_optimization_witness

    proof = validate_optimization_witness()
    if abs(float(proof["fcfs_objective"]) - 670.0) > 0.5:
        raise RuntimeError(f"Witness FCFS objective changed: {proof['fcfs_objective']}")
    if abs(float(proof["milp_objective"]) - 450.0) > 0.5:
        raise RuntimeError(f"Witness MILP objective changed: {proof['milp_objective']}")
    if abs(float(proof["optimal_objective"]) - 450.0) > 0.5:
        raise RuntimeError(f"Witness brute-force optimum changed: {proof['optimal_objective']}")

    service = SimulationService()
    config = SimulationConfig(
        dataset_mode="scenario",
        scenario_id="optimization_witness",
        n_flights=5,
        policies=["fcfs", "milp_one_shot"],
        noise_profiles=["zero"],
        noise_seed=0,
        run_mode="single_experiment",
    ).validate()
    result = service.run_from_config(config)
    fcfs = result.policy_results["fcfs"]
    milp = result.policy_results["milp_one_shot"]
    for policy_result in (fcfs, milp):
        if not policy_result.success:
            raise RuntimeError(f"Witness policy failed: {policy_result.policy_name}")
        if policy_result.metrics.n_executed != policy_result.metrics.n_flights:
            raise RuntimeError(f"Witness coverage failed: {policy_result.policy_name}")
        if policy_result.metrics.violation_count != 0:
            raise RuntimeError(f"Witness violation found: {policy_result.policy_name}")
    if milp.metrics.total_delay >= fcfs.metrics.total_delay:
        raise RuntimeError("Witness MILP is not strictly better than FCFS")
    manifest = service.export_results(result, output_dir, {"export_png": False})
    if not manifest.created_files:
        raise RuntimeError("Witness packaging smoke export produced no files")
    return 0


def main() -> int:
    try:
        if "--self-check" in sys.argv:
            return _run_self_check()
        if "--packaging-smoke" in sys.argv:
            index = sys.argv.index("--packaging-smoke")
            output_arg = " ".join(sys.argv[index + 1:]).strip()
            output = Path(output_arg) if output_arg else Path.cwd() / "packaging_smoke"
            return _run_packaging_smoke(output)
        if "--packaging-smoke-witness" in sys.argv:
            index = sys.argv.index("--packaging-smoke-witness")
            output_arg = " ".join(sys.argv[index + 1:]).strip()
            output = Path(output_arg) if output_arg else Path.cwd() / "packaging_smoke_witness"
            return _run_packaging_smoke_witness(output)

        from PySide6.QtWidgets import QApplication, QMessageBox
        from desktop.main_window import MainWindow

        app = QApplication.instance() or QApplication(sys.argv)
        window = MainWindow()
        window.show()
        return int(app.exec())
    except Exception as exc:
        log_path = write_startup_exception(exc)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            app = QApplication.instance() or QApplication(sys.argv)
            QMessageBox.critical(
                None,
                "VVTS MILP-DES",
                f"Không khởi động được ứng dụng. Chi tiết đã được ghi tại:\n{log_path}",
            )
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
