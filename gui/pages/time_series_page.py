from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QFrame,
    QCheckBox,
    QListWidget,
    QListWidgetItem,
)


# -----------------------------------------------------------
# Signal names shown in the picker.
#
# These are placeholders for now — just strings for the UI.
# Wiring them up to real solver attributes is a later step,
# once we've confirmed the exact accessor for each one.
# -----------------------------------------------------------
SIGNAL_NAMES = [
    "R_axis",
    "Z_axis",
    "a_minor",
    "Ip",
    *(f'GBP{i+1}T' for i in range(12)),
    *(f'GBP{i+1}N' for i in range(12)),
    *(f'flux_loops{i+1}' for i in range(5)),
    "beta_p",
]

MIN_SIGNALS = 1
MAX_SIGNALS = 6


class TimeSeriesPage(QWidget):

    def __init__(self, solver=None):
        super().__init__()

        self.solver = solver

        # Which signals are currently checked in the picker.
        # Starts with the first four so the layout has something
        # to show immediately.
        self.selected_signals = [
            "R_axis", "Z_axis", "a_minor"
        ]

        self.build_ui()

    # =====================================================
    # SOLVER
    # =====================================================

    def set_solver(self, solver):
        """
        Store the solver reference. No reconstruction runs here —
        the time series page doesn't compute anything yet.
        """
        self.solver = solver

    # =====================================================
    # UI
    # =====================================================

    def build_ui(self):

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(
            self.create_sidebar()
        )

        self.main_layout = QVBoxLayout()

        layout.addLayout(
            self.main_layout,
            stretch=1
        )

        self._rebuild_plot_panels()

    # -----------------------------------------------------
    # SIDEBAR
    # -----------------------------------------------------

    def create_sidebar(self):

        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(240)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        # -------------------------------------------------
        # Save contour toggle
        # -------------------------------------------------

        self.save_contour_checkbox = QCheckBox(
            "Save contour at each time step"
        )
        layout.addWidget(self.save_contour_checkbox)

        # -------------------------------------------------
        # Discharge parameters
        # -------------------------------------------------

        discharge_title = QLabel("DISCHARGE PARAMETERS")
        discharge_title.setObjectName("sectionTitle")
        layout.addWidget(discharge_title)

        discharge_line = QFrame()
        discharge_line.setFrameShape(QFrame.Shape.HLine)
        discharge_line.setFrameShadow(QFrame.Shadow.Plain)
        discharge_line.setObjectName("axisLine")
        layout.addWidget(discharge_line)

        discharge_grid = QGridLayout()
        discharge_grid.setContentsMargins(0, 0, 0, 0)
        discharge_grid.setHorizontalSpacing(12)
        discharge_grid.setVerticalSpacing(6)

        discharge_grid.addWidget(QLabel("Peak Ip"), 0, 0)
        discharge_grid.addWidget(QLabel("Duration"), 1, 0)
        discharge_grid.addWidget(QLabel("<β_p>"), 2, 0)

        self.peak_ip_label = QLabel("X")
        self.duration_label = QLabel("X")
        self.avg_beta_p_label = QLabel("X")

        for value_label in (
            self.peak_ip_label,
            self.duration_label,
            self.avg_beta_p_label,
        ):
            value_label.setAlignment(
                Qt.Alignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            )

        discharge_grid.addWidget(self.peak_ip_label, 0, 1)
        discharge_grid.addWidget(self.duration_label, 1, 1)
        discharge_grid.addWidget(self.avg_beta_p_label, 2, 1)

        discharge_grid.setColumnStretch(0, 0)
        discharge_grid.setColumnStretch(1, 1)

        layout.addLayout(discharge_grid)

        # -------------------------------------------------
        # Signal picker
        # -------------------------------------------------

        signals_title = QLabel(f"SIGNALS ({MIN_SIGNALS}-{MAX_SIGNALS})")
        signals_title.setObjectName("sectionTitle")
        layout.addWidget(signals_title)

        signals_line = QFrame()
        signals_line.setFrameShape(QFrame.Shape.HLine)
        signals_line.setFrameShadow(QFrame.Shadow.Plain)
        signals_line.setObjectName("axisLine")
        layout.addWidget(signals_line)

        self.signal_list = QListWidget()
        self.signal_list.setFixedHeight(180)

        for name in SIGNAL_NAMES:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked
                if name in self.selected_signals
                else Qt.CheckState.Unchecked
            )
            self.signal_list.addItem(item)

        self.signal_list.itemChanged.connect(
            self._on_signal_selection_changed
        )

        layout.addWidget(self.signal_list)

        layout.addStretch()

        return sidebar

    def _on_signal_selection_changed(self, changed_item):

        checked = [
            self.signal_list.item(i).text()
            for i in range(self.signal_list.count())
            if self.signal_list.item(i).checkState() == Qt.CheckState.Checked
        ]

        # Enforce the 4-6 selection bound. If this particular edit
        # pushed the count out of range, revert just this item
        # without re-triggering this handler recursively.
        if len(checked) > MAX_SIGNALS or len(checked) < MIN_SIGNALS:
            self.signal_list.blockSignals(True)

            if changed_item.checkState() == Qt.CheckState.Checked:
                changed_item.setCheckState(Qt.CheckState.Unchecked)
            else:
                changed_item.setCheckState(Qt.CheckState.Checked)

            self.signal_list.blockSignals(False)
            return

        self.selected_signals = checked

        self._rebuild_plot_panels()

    # -----------------------------------------------------
    # MAIN AREA (placeholder stacked panels)
    # -----------------------------------------------------

    def _rebuild_plot_panels(self):
        """
        Rebuild the stacked panels to match the currently selected
        signals. These are plain placeholders for now — no plotting
        or solver data yet, just the layout taking shape.
        """

        # Clear out any existing panels
        while self.main_layout.count():
            item = self.main_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for name in self.selected_signals:
            self.main_layout.addWidget(
                self._placeholder_panel(name)
            )

    def _placeholder_panel(self, label_text):

        frame = QFrame()
        frame.setFrameShape(QFrame.Box)
        frame.setMinimumHeight(80)

        layout = QVBoxLayout(frame)
        layout.setContentsMargins(8, 4, 8, 4)

        label = QLabel(label_text)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

        layout.addWidget(label)

        return frame