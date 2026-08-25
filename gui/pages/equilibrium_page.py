from PySide6.QtWidgets import QWidget, QGridLayout, QHBoxLayout, QFrame


class EquilibriumPage(QWidget):

    def __init__(self):
        super().__init__()

        self.build_ui()

    def build_ui(self):

        layout = QGridLayout(self)

        self.psi_plot = self.placeholder()
        self.current_plot = self.placeholder()
        self.pressure_plot = self.placeholder()

        self.delta_plot = self.placeholder()
        self.residual_plot = self.placeholder()

        # Top row: 3 equal plots
        layout.addWidget(self.psi_plot, 0, 0)
        layout.addWidget(self.current_plot, 0, 1)
        layout.addWidget(self.pressure_plot, 0, 2)

        # Bottom row: 2 equal plots across the full width
        bottom_layout = QHBoxLayout()

        bottom_layout.addWidget(self.delta_plot)
        bottom_layout.addWidget(self.residual_plot)

        layout.addLayout(bottom_layout, 1, 0, 1, 3)

        layout.setRowStretch(0, 3)
        layout.setRowStretch(1, 2)

    def placeholder(self):

        frame = QFrame()
        frame.setFrameShape(QFrame.Box)
        frame.setMinimumSize(250, 250)

        return frame