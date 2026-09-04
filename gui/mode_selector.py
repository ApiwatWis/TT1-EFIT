from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QWidget,
    QHBoxLayout,
    QPushButton,
)


class ModeSelector(QWidget):

    single_step_selected = Signal()
    time_series_selected = Signal()

    def __init__(self):
        super().__init__()

        self.build_ui()

    def build_ui(self):

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.single_step_button = QPushButton(
            "SINGLE TIME STEP"
        )

        self.time_series_button = QPushButton(
            "TIME SERIES"
        )

        self.single_step_button.setCheckable(True)
        self.time_series_button.setCheckable(True)

        # Single time step is the initial mode
        self.single_step_button.setChecked(True)

        layout.addWidget(self.single_step_button)
        layout.addWidget(self.time_series_button)

        # Connections
        self.single_step_button.clicked.connect(
            self.select_single_step
        )

        self.time_series_button.clicked.connect(
            self.select_time_series
        )

    def select_single_step(self):

        self.single_step_button.setChecked(True)
        self.time_series_button.setChecked(False)

        self.single_step_selected.emit()

    def select_time_series(self):

        self.single_step_button.setChecked(False)
        self.time_series_button.setChecked(True)

        self.time_series_selected.emit()