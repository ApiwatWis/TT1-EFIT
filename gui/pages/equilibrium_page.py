from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QGridLayout,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QFrame,
)

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.ticker import ScalarFormatter

from core.weight import calc_sigma_preshot

def draw_contourf(ax, values, contour_label, solver):
 
    R, Z, field = values
 
    contourf = ax.contourf(
        R,
        Z,
        field,
        cmap="magma",
        levels=20
    )
 
    # -------------------------------------------------
    # Magnetic axis marker
    # -------------------------------------------------
 
    ax.plot(solver.R_axis, solver.Z_axis, marker='x', color='white', markersize=12)
 
    # -------------------------------------------------
    # Limiters
    # -------------------------------------------------
 
    for i, lim in enumerate(solver.tt1.wall.limiter):
        if len(lim.r) > 0 and len(lim.z) > 0:
            ax.plot(lim.r, lim.z, 'grey', linewidth=1, label=lim.name if i == 0 else "")
 
    # -------------------------------------------------
    # Vessel
    # -------------------------------------------------
 
    for i, ves in enumerate(solver.tt1.wall.vessel):
        if len(ves.r) > 0 and len(ves.z) > 0:
            ax.plot(ves.r, ves.z, '-', color='grey', linewidth=2, label=ves.name if i == 0 else "")

    # LCFS
    ax.contour(solver.grid.R, solver.grid.Z, solver.psi_i_plasma, levels=[solver.psi_edge], 
            colors='white', linewidths=1, linestyles='--')
 
    ax.set_aspect("equal")
    ax.tick_params(labelsize=8)
 
    cbar = ax.figure.colorbar(
        contourf,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )
 
    cbar.set_label(contour_label, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
 
    # Scientific notation with a single multiplier at the top
    formatter = ScalarFormatter(useMathText=False)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
 
    cbar.ax.yaxis.set_major_formatter(formatter)
 
    # Force plain "1e-3" instead of "×10⁻³"
    cbar.ax.yaxis.get_offset_text().set_fontsize(7)


    ax.set_xlim(solver.grid.R[0, 0], solver.grid.R[-1, 0])
    ax.set_ylim(solver.grid.Z[0, 0], solver.grid.Z[0, -1])
    return contourf


class EquilibriumPage(QWidget):

    def __init__(self, solver):
        super().__init__()

        self.solver = solver
        self.build_ui()

    def export(self):
        if self.solver is None:
            return
        self.solver.save_geqdsk()

    def set_solver(self, solver, time_edit):
        self.solver = solver
        # --- setup automatic weights ---
        self.solver.set_sigma(
            calc_sigma_preshot(self.solver)[0]
        )

        self.solver.step_reconstruction(float(time_edit))

        self.update_axis_values()
        self.update_optimization_values()
        self.update_plots()

    def update_axis_values(self):

        if self.solver is None:
            self.r_axis_label.setText("X")
            self.z_axis_label.setText("X")
            self.a_minor_label.setText("X")

        else:
            self.r_axis_label.setText(f"{self.solver.R_axis:.3f} ± {self.solver.R_err:.3f}")
            self.z_axis_label.setText(f"{self.solver.Z_axis:.3f} ± {self.solver.Z_err:.3f}")
            self.a_minor_label.setText(f"{self.solver.a_minor:.3f}")

    def update_optimization_values(self):

        if self.solver is None:
            self.delta_psi_label.setText("X")
            self.convergence_label.setText("X")
            self.iterations_label.setText("X")
            self.residual_label.setText("X")

        else:
            delta_psi = self.solver.delta_psi_record[-1]
            residual = self.solver.residual_record[-1]
            converged = delta_psi < self.solver.tolerance
            beta = self.solver.beta

            self.delta_psi_label.setText(f"{delta_psi:.3e}")
            self.convergence_label.setText("True" if converged else "False")
            self.iterations_label.setText(f"{self.solver.total_iteration}")
            self.residual_label.setText(f"{residual:.3e}")
            self.beta_poloidal_label.setText(f"{beta:.3e}")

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

        # -------------------------------------------------
        # Optimization values
        # -------------------------------------------------
        optimization_grid = QGridLayout()
        optimization_grid.setContentsMargins(0, 0, 0, 0)
        optimization_grid.setHorizontalSpacing(12)
        optimization_grid.setVerticalSpacing(6)

        # Left column: labels
        optimization_grid.addWidget(QLabel("|Δψ|"), 0, 0)
        optimization_grid.addWidget(QLabel("Convergence"), 1, 0)
        optimization_grid.addWidget(QLabel("# iterations"), 2, 0)
        optimization_grid.addWidget(QLabel("Residual"), 3, 0)
        optimization_grid.addWidget(QLabel("βp"), 4, 0)

        # Right column: values
        self.delta_psi_label = QLabel("X")
        self.convergence_label = QLabel("X")
        self.iterations_label = QLabel("X")
        self.residual_label = QLabel("X")
        self.beta_poloidal_label = QLabel("X")

        for value_label in (
            self.delta_psi_label,
            self.convergence_label,
            self.iterations_label,
            self.residual_label,
            self.beta_poloidal_label
        ):
            value_label.setAlignment(
                Qt.Alignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            )

        optimization_grid.addWidget(self.delta_psi_label, 0, 1)
        optimization_grid.addWidget(self.convergence_label, 1, 1)
        optimization_grid.addWidget(self.iterations_label, 2, 1)
        optimization_grid.addWidget(self.residual_label, 3, 1)
        optimization_grid.addWidget(self.beta_poloidal_label, 4, 1)

        # Push value column to the right edge
        optimization_grid.setColumnStretch(0, 0)
        optimization_grid.setColumnStretch(1, 1)

        layout.addLayout(optimization_grid)

        self.update_optimization_values()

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

        self.psi_canvas, self.psi_figure = self.create_canvas()
        self.current_canvas, self.current_figure = self.create_canvas()
        self.pressure_canvas, self.pressure_figure = self.create_canvas()

        layout.addWidget(self.psi_canvas, 0, 0)
        layout.addWidget(self.current_canvas, 0, 1)
        layout.addWidget(self.pressure_canvas, 0, 2)

        # -------------------------------------------------
        # Corresponding error plots
        # -------------------------------------------------

        self.psi_error_canvas, self.psi_error_figure = self.create_canvas()
        self.current_error_canvas, self.current_error_figure = self.create_canvas()
        self.pressure_error_canvas, self.pressure_error_figure = self.create_canvas()

        layout.addWidget(self.psi_error_canvas, 1, 0)
        layout.addWidget(self.current_error_canvas, 1, 1)
        layout.addWidget(self.pressure_error_canvas, 1, 2)

        # -------------------------------------------------
        # Convergence and residual plots
        # -------------------------------------------------

        self.delta_canvas, self.delta_figure = self.create_canvas()
        self.residual_canvas, self.residual_figure = self.create_canvas()

        bottom_layout = QHBoxLayout()

        bottom_layout.addWidget(self.delta_canvas)
        bottom_layout.addWidget(self.residual_canvas)

        layout.addLayout(bottom_layout, 2, 0, 1, 3)

        # -------------------------------------------------
        # Row proportions
        # -------------------------------------------------

        layout.setRowStretch(0, 5)  # Contours
        layout.setRowStretch(1, 5)  # Errors
        layout.setRowStretch(2, 2)  # Convergence / residual

        return layout

    def create_canvas(self):

        figure = Figure(figsize=(4, 3), constrained_layout=True)
        canvas = FigureCanvasQTAgg(figure)

        return canvas, figure

    def update_plots(self):

        if self.solver is None:
            return

        # -------------------------------------------------
        # Contour plots
        #
        # NOTE: swap these attribute names for whatever
        # your solver actually exposes; each is expected
        # to be an (R, Z, field) tuple.
        # -------------------------------------------------

        contour_plots = (
            (self.psi_canvas, self.psi_figure,
             self.solver.psi_i_plasma, "-Poloidal Flux/2π", r"$\psi$ [Wb/rad]"),
            (self.current_canvas, self.current_figure,
             self.solver.J_phi_scaled, "Toroidal Current", r"J [A/m$^2$]"),
            (self.pressure_canvas, self.pressure_figure,
             self.solver.plasma_pressure, "Pressure", "p [Pa]"),
            (self.psi_error_canvas, self.psi_error_figure,
             self.solver.sigma_psi, "Flux Error", r"$\Delta\psi$"),
            (self.current_error_canvas, self.current_error_figure,
             self.solver.sigma_J, "Current Error", r"$\Delta J$"),
            (self.pressure_error_canvas, self.pressure_error_figure,
             self.solver.sigma_pressure, "Pressure Error", r"$\Delta p$"),
        )

        for canvas, figure, values, _, contour_label in contour_plots:

            # Clear the whole figure (not just the axes) so the
            # old colorbar doesn't stick around next to the new one
            figure.clear()
            ax = figure.add_subplot(111)

            draw_contourf(ax, (self.solver.grid.R, self.solver.grid.Z, values), contour_label, solver=self.solver)

            canvas.draw_idle()

        # -------------------------------------------------
        # Convergence / residual plots
        #
        # NOTE: again, swap these for your solver's actual
        # history attributes (expected to be simple sequences).
        # -------------------------------------------------

        convergence_plots = (
            (self.delta_canvas, self.delta_figure,
             self.solver.delta_psi_record, "", r"$|\Delta \psi|$"),
            (self.residual_canvas, self.residual_figure,
             self.solver.residual_record, "", "Residual2"),
        )

        for canvas, figure, history, title, ylabel in convergence_plots:

            figure.clear()
            ax = figure.add_subplot(111)

            ax.plot(history, color='black')
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Iteration", fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.set_yscale('log')

            ax.axvline(self.solver.first_num_iteration, ls='--', color='red')

            canvas.draw_idle()

    def placeholder(self):

        frame = QFrame()
        frame.setFrameShape(QFrame.Box)
        frame.setMinimumSize(250, 150)

        return frame