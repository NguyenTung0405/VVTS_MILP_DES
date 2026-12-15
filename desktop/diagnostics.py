"""Startup diagnostics for the no-console desktop build."""

from __future__ import annotations

import traceback
from datetime import datetime, timezone
from pathlib import Path

from desktop.resources import startup_log_path


def write_startup_exception(exc: BaseException) -> Path:
    path = startup_log_path()
    lines = [
        "=" * 72,
        datetime.now(timezone.utc).isoformat(),
        f"{type(exc).__name__}: {exc}",
        traceback.format_exc(),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return path
