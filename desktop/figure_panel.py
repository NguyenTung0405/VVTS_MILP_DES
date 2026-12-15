"""Matplotlib figure embedding widgets for the PySide6 desktop app."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class FigurePanel(QWidget):
    """A small reusable panel that swaps Matplotlib figures safely."""

    def __init__(self, placeholder: str = "Chưa có dữ liệu") -> None:
        super().__init__()
        self._placeholder_text = placeholder
        self._canvas: FigureCanvasQTAgg | None = None
        self._toolbar: NavigationToolbar2QT | None = None
        self.placeholder_label = QLabel(placeholder)
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setWordWrap(True)

        self._layout = QVBoxLayout(self)
        self._layout.addWidget(self.placeholder_label, 1)

    @property
    def canvas(self) -> FigureCanvasQTAgg | None:
        return self._canvas

    def set_figure(self, figure: Figure) -> None:
        self._remove_canvas()
        self.placeholder_label.hide()
        self._canvas = FigureCanvasQTAgg(figure)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)
        self._layout.addWidget(self._toolbar)
        self._layout.addWidget(self._canvas, 1)
        self._canvas.draw_idle()

    def set_placeholder(self, message: str) -> None:
        self.clear(message)

    def clear(self, message: str | None = None) -> None:
        self._remove_canvas()
        self.placeholder_label.setText(message or self._placeholder_text)
        self.placeholder_label.show()
        if self.placeholder_label.parent() is None:
            self._layout.addWidget(self.placeholder_label, 1)

    def _remove_canvas(self) -> None:
        for widget_name in ("_toolbar", "_canvas"):
            widget = getattr(self, widget_name)
            if widget is not None:
                self._layout.removeWidget(widget)
                widget.setParent(None)
                widget.deleteLater()
                setattr(self, widget_name, None)
