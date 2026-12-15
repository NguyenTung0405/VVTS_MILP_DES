"""PyInstaller-friendly launcher equivalent to ``python -m desktop``."""

from __future__ import annotations

from desktop.main import main


if __name__ == "__main__":
    raise SystemExit(main())
