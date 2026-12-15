"""Background workers for the PySide6 desktop application."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import QObject, Signal, Slot

from services.simulation_service import (
    CancellationToken,
    SimulationCancelled,
    SimulationConfig,
    SimulationService,
    structured_error,
)


class SimulationWorker(QObject):
    started = Signal()
    progress = Signal(int, int, object)
    log = Signal(str)
    result = Signal(object)
    error = Signal(object)
    cancelled = Signal(object)
    finished = Signal()

    def __init__(
        self,
        service: SimulationService,
        config: SimulationConfig,
        cancellation_token: CancellationToken | None = None,
        flights: pd.DataFrame | None = None,
    ) -> None:
        super().__init__()
        self.service = service
        self.config = config
        self.cancellation_token = cancellation_token or CancellationToken()
        self.flights = None if flights is None else flights.copy().reset_index(drop=True)

    def cancel(self) -> None:
        self.cancellation_token.cancel()

    def _run_service(self):
        kwargs = {
            "progress_callback": lambda done, total, payload: self.progress.emit(done, total, payload),
            "log_callback": self.log.emit,
            "cancel_check": self.cancellation_token.is_cancelled,
        }
        try:
            signature = inspect.signature(self.service.run_from_config)
            if "flights" in signature.parameters:
                kwargs["flights"] = self.flights
        except (TypeError, ValueError):
            kwargs["flights"] = self.flights
        return self.service.run_from_config(self.config, **kwargs)

    @Slot()
    def run(self) -> None:
        self.started.emit()
        try:
            result = self._run_service()
            if self.cancellation_token.is_cancelled():
                self.cancelled.emit(result)
            else:
                self.result.emit(result)
        except SimulationCancelled as exc:
            self.log.emit("[WARNING] Da dung tac vu")
            self.cancelled.emit(exc.partial_result)
        except Exception as exc:  # pragma: no cover - detail asserted through signal payload
            self.error.emit(structured_error(exc))
        finally:
            self.finished.emit()


class ExportWorker(QObject):
    started = Signal()
    log = Signal(str)
    result = Signal(object)
    error = Signal(object)
    finished = Signal()

    def __init__(
        self,
        service: SimulationService,
        result: Any,
        output_dir: str | Path,
        options: dict | None = None,
    ) -> None:
        super().__init__()
        self.service = service
        self.result_object = result
        self.output_dir = Path(output_dir)
        self.options = dict(options or {})

    @Slot()
    def run(self) -> None:
        self.started.emit()
        try:
            options = dict(self.options)
            options["log_callback"] = self.log.emit
            manifest = self.service.export_results(self.result_object, self.output_dir, options)
            self.result.emit(manifest)
        except Exception as exc:  # pragma: no cover - asserted through signal payload
            self.error.emit(structured_error(exc))
        finally:
            self.finished.emit()
