from PySide6.QtWidgets import QWidget, QGridLayout, QHBoxLayout, QFrame


class EquilibriumPage(QWidget):

    def __init__(self, solver):
        super().__init__()

        self.build_ui()
        self.solver = solver

    def set_solver(self, solver):
        self.solver = solver

        self.solver.step_reconstruction(0.340)

    def build_ui(self):

        layout = QGridLayout(self)

        # -------------------------------------------------
        # Main contour plots
        # -------------------------------------------------

        self.psi_plot = self.placeholder()
        self.current_plot = self.placeholder()
        self.pressure_plot = self.placeholder()

        layout.addWidget(self.psi_plot, 0, 0)
        layout.addWidget(self.current_plot, 0, 1)
        layout.addWidget(self.pressure_plot, 0, 2)

        # -------------------------------------------------
        # Corresponding error plots
        # -------------------------------------------------

        self.psi_error_plot = self.placeholder()
        self.current_error_plot = self.placeholder()
        self.pressure_error_plot = self.placeholder()

        layout.addWidget(self.psi_error_plot, 1, 0)
        layout.addWidget(self.current_error_plot, 1, 1)
        layout.addWidget(self.pressure_error_plot, 1, 2)

        # -------------------------------------------------
        # Convergence and residual plots
        # -------------------------------------------------

        self.delta_plot = self.placeholder()
        self.residual_plot = self.placeholder()

        bottom_layout = QHBoxLayout()

        bottom_layout.addWidget(self.delta_plot)
        bottom_layout.addWidget(self.residual_plot)

        layout.addLayout(bottom_layout, 2, 0, 1, 3)

        # -------------------------------------------------
        # Row proportions
        # -------------------------------------------------

        layout.setRowStretch(0, 5)  # Contours
        layout.setRowStretch(1, 5)  # Errors
        layout.setRowStretch(2, 2)  # Convergence / residual

    def placeholder(self):

        frame = QFrame()
        frame.setFrameShape(QFrame.Box)
        frame.setMinimumSize(250, 150)

        return frame