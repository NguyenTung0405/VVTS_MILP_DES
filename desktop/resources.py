"""Desktop resource helpers re-exported for packaging scripts and tests."""

from __future__ import annotations

from models.runtime_resources import (
    APP_NAME,
    CBC_RELATIVE_PATH,
    CbcResolution,
    app_data_dir,
    get_bundled_cbc_path,
    get_source_cbc_path,
    is_frozen,
    log_dir,
    resolve_cbc_path,
    resource_base,
    resource_path,
    startup_log_path,
)


__all__ = [
    "APP_NAME",
    "CBC_RELATIVE_PATH",
    "CbcResolution",
    "app_data_dir",
    "get_bundled_cbc_path",
    "get_source_cbc_path",
    "is_frozen",
    "log_dir",
    "resolve_cbc_path",
    "resource_base",
    "resource_path",
    "startup_log_path",
]
