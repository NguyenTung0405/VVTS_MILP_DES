import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication

from desktop.main_window import MainWindow


def _app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_scenario_selector_seed_split_and_witness_lock():
    _app()
    window = MainWindow()
    try:
        ids = [
            window.scenario_combo.itemData(i)
            for i in range(window.scenario_combo.count())
        ]
        assert {"baseline_sparse", "congested_mixed", "optimization_witness"} <= set(ids)

        window.scenario_combo.setCurrentIndex(ids.index("congested_mixed"))
        assert window.n_flights_spin.isEnabled()
        assert window.dataset_seed_spin.isEnabled()
        assert "policy" in window.scenario_description_label.text()

        window.scenario_combo.setCurrentIndex(ids.index("optimization_witness"))
        assert window.n_flights_spin.value() == 5
        assert not window.n_flights_spin.isEnabled()
        assert not window.dataset_seed_spin.isEnabled()

        window.noise_seed_spin.setValue(77)
        window.base_noise_seed_spin.setValue(88)
        config = window.build_config()
        assert config.noise_seed == 77
        assert config.base_noise_seed == 88
        assert config.dataset_seed is None
    finally:
        window.close()


def test_witness_generate_button_populates_dataset_offscreen(monkeypatch):
    _app()
    window = MainWindow()
    try:
        monkeypatch.setattr(window, "_show_user_error", lambda *args, **kwargs: None)
        ids = [
            window.scenario_combo.itemData(i)
            for i in range(window.scenario_combo.count())
        ]
        window.scenario_combo.setCurrentIndex(ids.index("optimization_witness"))
        window.generate_sample_data()
        assert window.current_input_flights is not None
        assert len(window.current_input_flights) == 5
        assert set(window.current_input_flights["id"]) == {"W1", "W2", "W3", "W4", "W5"}
        assert "optimization_witness" in (window.current_scenario_metadata or {}).get("scenario_id", "")
        assert window.input_flights_model.rowCount() == 5
    finally:
        window.close()
