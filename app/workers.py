"""Qt worker threads so CBC/DES never block the GUI event loop."""

from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal


class FunctionWorker(QThread):
    """Run fn(*args, **kwargs) on a background thread.

    Signals:
      done(object)          -> fn's return value
      failed(str)           -> formatted traceback
      progressed(int, int)  -> (current, total) when fn accepts progress_cb
    """
    done = Signal(object)
    failed = Signal(str)
    progressed = Signal(int, int)

    def __init__(self, fn, *args, with_progress: bool = False, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        if with_progress:
            self._kwargs["progress_cb"] = lambda cur, tot: \
                self.progressed.emit(int(cur), int(tot))

    def run(self):
        try:
            self.done.emit(self._fn(*self._args, **self._kwargs))
        except Exception:
            self.failed.emit(traceback.format_exc())
