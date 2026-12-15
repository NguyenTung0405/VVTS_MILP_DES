"""Runtime resource helpers for source and PyInstaller-frozen execution."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


APP_NAME = "VVTS_MILP_DES"
CBC_RELATIVE_PATH = Path("pulp") / "solverdir" / "cbc" / "win" / "i64" / "cbc.exe"


@dataclass(frozen=True)
class CbcResolution:
    path: Path | None
    source: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.path is not None and self.error is None


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def resource_base() -> Path:
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        return Path(bundle_root)
    return Path(__file__).resolve().parent.parent


def resource_path(*parts: str | os.PathLike) -> Path:
    path = resource_base()
    for part in parts:
        path /= Path(part)
    return path


def app_data_dir() -> Path:
    root = os.environ.get("LOCALAPPDATA")
    if root:
        base = Path(root)
    else:
        base = Path.home() / "AppData" / "Local"
    path = base / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def log_dir() -> Path:
    path = app_data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def startup_log_path() -> Path:
    return log_dir() / "startup.log"


def get_bundled_cbc_path() -> Path | None:
    for candidate in (
        resource_path(CBC_RELATIVE_PATH),
        resource_path("_internal", CBC_RELATIVE_PATH),
        resource_path("cbc.exe"),
    ):
        if candidate.exists():
            return candidate
    return None


def get_source_cbc_path() -> Path | None:
    try:
        import pulp

        path = Path(pulp.PULP_CBC_CMD().path).resolve()
    except Exception:
        return None
    return path if path.exists() else None


def resolve_cbc_path() -> CbcResolution:
    if is_frozen():
        bundled = get_bundled_cbc_path()
        if bundled is None:
            return CbcResolution(
                path=None,
                source="bundled",
                error=f"Bundled CBC not found at {CBC_RELATIVE_PATH.as_posix()}",
            )
        return CbcResolution(path=bundled, source="bundled")

    source = get_source_cbc_path()
    if source is None:
        return CbcResolution(path=None, source="source", error="PuLP CBC binary not found")
    return CbcResolution(path=source, source="source")
