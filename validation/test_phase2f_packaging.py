"""Phase 2F packaging tests that do not require building the EXE."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from desktop import main as desktop_main
from models import milp_solver
from models import runtime_resources
from models.scenario_generator import brute_force_optimum, generate_scenario_dataset, validate_optimization_witness


def _clear_frozen(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)


def test_01_resource_locator_source_mode(monkeypatch):
    _clear_frozen(monkeypatch)
    assert not runtime_resources.is_frozen()
    assert runtime_resources.resource_base() == ROOT
    cbc = runtime_resources.resolve_cbc_path()
    assert cbc.ok
    assert cbc.source == "source"
    assert cbc.path is not None
    assert cbc.path.name.lower() == "cbc.exe"


def test_02_resource_locator_frozen_mode(monkeypatch, tmp_path):
    bundled = tmp_path / runtime_resources.CBC_RELATIVE_PATH
    bundled.parent.mkdir(parents=True)
    bundled.write_text("fake cbc", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    assert runtime_resources.is_frozen()
    assert runtime_resources.resource_base() == tmp_path
    assert runtime_resources.get_bundled_cbc_path() == bundled
    cbc = runtime_resources.resolve_cbc_path()
    assert cbc.ok
    assert cbc.source == "bundled"
    assert cbc.path == bundled


def test_03_cbc_path_injection(monkeypatch, tmp_path):
    _clear_frozen(monkeypatch)
    solver = milp_solver._make_cbc_solver(time_limit=1, warm_start=False, keep_files=False)
    assert solver.path

    bundled = tmp_path / runtime_resources.CBC_RELATIVE_PATH
    bundled.parent.mkdir(parents=True)
    bundled.write_text("fake cbc", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    frozen_solver = milp_solver._make_cbc_solver(time_limit=1, warm_start=False, keep_files=False)
    assert Path(frozen_solver.path) == bundled

    bundled.unlink()
    with pytest.raises(FileNotFoundError):
        milp_solver._make_cbc_solver(time_limit=1, warm_start=False, keep_files=False)


def test_04_no_absolute_development_paths():
    files = [
        ROOT / "VVTS_MILP_DES.spec",
        ROOT / "build_windows.ps1",
        ROOT / "clean_build.ps1",
        ROOT / "docs" / "BUILD_WINDOWS.md",
        ROOT / "docs" / "RELEASE_CHECKLIST.md",
        ROOT / "models" / "runtime_resources.py",
        ROOT / "desktop" / "resources.py",
    ]
    pattern = re.compile(r"C:\\Users\\|Documents\\VAA|Downloads\\CODEX", re.IGNORECASE)
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not pattern.search(text), path


def test_05_entry_point_import_no_window():
    assert callable(desktop_main.main)
    launcher = (ROOT / "run_desktop.py").read_text(encoding="utf-8")
    assert "from desktop.main import main" in launcher
    assert "MainWindow()" not in launcher


def test_06_spec_validation():
    spec = (ROOT / "VVTS_MILP_DES.spec").read_text(encoding="utf-8")
    assert "run_desktop.py" in spec
    assert 'name="VVTS_MILP_DES"' in spec
    assert "console=False" in spec
    assert "cbc.exe" in spec or "cbc_source" in spec
    assert "streamlit" in spec
    assert "COLLECT(" in spec
    assert "data\" / \"scenarios" in spec
    assert "data\") / \"scenarios" in spec


def test_07_build_script_validation():
    script = (ROOT / "build_windows.ps1").read_text(encoding="utf-8")
    assert "python -m PyInstaller --clean --noconfirm VVTS_MILP_DES.spec" in script
    assert "dist\\VVTS_MILP_DES\\VVTS_MILP_DES.exe" in script
    assert "BUILD_INFO.txt" in script
    assert "test_phase2f_packaging.py" in script
    assert "throw" in script
    assert "C:\\Users\\" not in script


def test_08_clean_script_validation():
    script = (ROOT / "clean_build.ps1").read_text(encoding="utf-8")
    assert '"build", "dist", "release"' in script
    assert "*.mps,*.mst,*.sol" in script
    assert "C:\\Users\\" not in script


def test_09_source_witness_resources_exist_and_load():
    csv_path = ROOT / "data" / "scenarios" / "optimization_witness.csv"
    expected_path = ROOT / "data" / "scenarios" / "optimization_witness_expected.json"
    assert csv_path.exists()
    assert expected_path.exists()
    dataset = generate_scenario_dataset("optimization_witness")
    assert len(dataset.flights) == 5
    proof = validate_optimization_witness()
    assert proof["optimal_objective"] == 450.0


def test_10_frozen_witness_resources_load_from_meipass(monkeypatch, tmp_path):
    src_dir = ROOT / "data" / "scenarios"
    bundled_dir = tmp_path / "data" / "scenarios"
    bundled_dir.mkdir(parents=True)
    for name in ("optimization_witness.csv", "optimization_witness_expected.json"):
        (bundled_dir / name).write_bytes((src_dir / name).read_bytes())

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    dataset = generate_scenario_dataset("optimization_witness")
    assert len(dataset.flights) == 5
    proof = brute_force_optimum(dataset.flights)
    assert proof["optimal_objective"] == 450.0


def test_11_entry_point_has_witness_packaging_smoke():
    source = (ROOT / "desktop" / "main.py").read_text(encoding="utf-8")
    assert "--packaging-smoke-witness" in source
    assert "optimization_witness" in source
