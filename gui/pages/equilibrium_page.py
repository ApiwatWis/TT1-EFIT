from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QGridLayout,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QFrame,
)


class EquilibriumPage(QWidget):

    def __init__(self, solver):
        super().__init__()

        self.solver = solver
        self.build_ui()

    def set_solver(self, solver, time_edit):
        self.solver = solver
        self.solver.step_reconstruction(float(time_edit))
        self.update_axis_values()

    def update_axis_values(self):

        if self.solver is None:
            self.r_axis_label.setText("X")
            self.z_axis_label.setText("X")
            self.a_minor_label.setText("X")

        else:
            self.r_axis_label.setText(f"{self.solver.R_axis:.3f} ± {self.solver.R_err:.3f}")
            self.z_axis_label.setText(f"{self.solver.Z_axis:.3f} ± {self.solver.Z_err:.3f}")
            self.a_minor_label.setText(f"{self.solver.a_minor:.3f}")

    def build_ui(self):

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # -------------------------------------------------
        # Sidebar
        # -------------------------------------------------

        layout.addWidget(
            self.create_sidebar()
        )

        # -------------------------------------------------
        # Plots
        # -------------------------------------------------

        layout.addLayout(
            self.create_plots(),
            stretch=1
        )

    # =====================================================
    # SIDEBAR
    # =====================================================

    def create_sidebar(self):
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)

        # -------------------------------------------------
        # AXIS title
        # -------------------------------------------------
        axis_title = QLabel("AXIS")
        axis_title.setObjectName("sectionTitle")
        layout.addWidget(axis_title)

        # -------------------------------------------------
        # Axis separator
        # -------------------------------------------------
        axis_line = QFrame()
        axis_line.setFrameShape(QFrame.Shape.HLine)
        axis_line.setFrameShadow(QFrame.Shadow.Plain)
        axis_line.setObjectName("axisLine")
        layout.addWidget(axis_line)

        # -------------------------------------------------
        # Axis values
        # -------------------------------------------------
        axis_grid = QGridLayout()
        axis_grid.setContentsMargins(0, 0, 0, 0)
        axis_grid.setHorizontalSpacing(12)
        axis_grid.setVerticalSpacing(6)

        # Left column: labels
        axis_grid.addWidget(QLabel("R axis [m]"), 0, 0)
        axis_grid.addWidget(QLabel("Z axis [m]"), 1, 0)
        axis_grid.addWidget(QLabel("a minor [m]"), 2, 0)

        # Right column: values
        self.r_axis_label = QLabel("X")
        self.z_axis_label = QLabel("X")
        self.a_minor_label = QLabel("X")

        for value_label in (
            self.r_axis_label,
            self.z_axis_label,
            self.a_minor_label,
        ):
            value_label.setAlignment(
                Qt.Alignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            )
        axis_grid.addWidget(self.r_axis_label, 0, 1)
        axis_grid.addWidget(self.z_axis_label, 1, 1)
        axis_grid.addWidget(self.a_minor_label, 2, 1)

        # Push value column to the right edge
        axis_grid.setColumnStretch(0, 0)
        axis_grid.setColumnStretch(1, 1)

        layout.addLayout(axis_grid)

        self.update_axis_values()

        # -------------------------------------------------
        # OPTIMIZATION title
        # -------------------------------------------------
        optimization_title = QLabel("OPTIMIZATION")
        optimization_title.setObjectName("sectionTitle")
        layout.addWidget(optimization_title)

        # -------------------------------------------------
        # Optimization separator
        # -------------------------------------------------
        optimization_line = QFrame()
        optimization_line.setFrameShape(QFrame.Shape.HLine)
        optimization_line.setFrameShadow(QFrame.Shadow.Plain)
        optimization_line.setObjectName("axisLine")
        layout.addWidget(optimization_line)

        layout.addStretch()

        return sidebar
    # =====================================================
    # PLOTS
    # =====================================================
    def create_plots(self):

        layout = QGridLayout()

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

        return layout

    def placeholder(self):

        frame = QFrame()
        frame.setFrameShape(QFrame.Box)
        frame.setMinimumSize(250, 150)

        return frame