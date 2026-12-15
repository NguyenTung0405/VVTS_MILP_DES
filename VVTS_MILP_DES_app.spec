# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the NEW VVTS MILP-DES desktop application.

Entry point: run_vvts_app.py (GUI + --self-test + --screenshot).
Bundles: PySide6, PuLP + CBC binary, SimPy, pandas/NumPy, matplotlib,
the cached VVTS dataset and the whole chapter3 core.

Build:
    pyinstaller VVTS_MILP_DES_app.spec --noconfirm \
        --distpath dist_app --workpath build_app
Output: dist_app/VVTS_MILP_DES/VVTS_MILP_DES.exe
"""

from pathlib import Path

import pulp
from PyInstaller.utils.hooks import collect_data_files

block_cipher = None
project_root = Path.cwd()
cbc_source = Path(pulp.PULP_CBC_CMD().path).resolve()
cbc_dest = str(Path("pulp") / "solverdir" / "cbc" / "win" / "i64")

datas = []
datas += collect_data_files("matplotlib")
datas += collect_data_files("pulp", includes=["solverdir/cbc/**"])
# Cached datasets: land in _internal/data/, exactly where
# chapter3.dataset resolves its cache paths in frozen mode.
datas += [(str(project_root / "data" / "vvts_flights_50.csv"), "data")]
datas += [(str(project_root / "data" / "chapter3_flights_50.csv"), "data")]

binaries = [(str(cbc_source), cbc_dest)]

hiddenimports = [
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_agg",
    "pulp.apis.coin_api",
    "simpy",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtPrintSupport",   # required by matplotlib's Qt backend
]

a = Analysis(
    ["run_vvts_app.py"],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Legacy GUI / experiment stacks (must not ship in the new exe):
        "desktop", "dashboard", "services",
        "streamlit", "plotly", "watchdog", "altair",
        # Heavy unused libs:
        "scipy", "openpyxl", "IPython", "tkinter", "PIL.ImageTk",
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick", "PySide6.QtSql",
        "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
        "PySide6.QtGraphs", "PySide6.QtGraphsWidgets",
        "PySide6.QtQuick", "PySide6.QtQuickWidgets",
        "PySide6.QtQuickControls2",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VVTS_MILP_DES",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="VVTS_MILP_DES",
)
