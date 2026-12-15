# -*- mode: python ; coding: utf-8 -*-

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
datas += [(str(project_root / "data" / "scenarios"), str(Path("data") / "scenarios"))]

binaries = [(str(cbc_source), cbc_dest)]

hiddenimports = [
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_agg",
    "openpyxl",
    "pulp.apis.coin_api",
    "simpy",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtPrintSupport",
]


a = Analysis(
    ["run_desktop.py"],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "streamlit",
        "dashboard",
        "watchdog",
        "altair",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtSql",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtGraphs",
        "PySide6.QtGraphsWidgets",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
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
