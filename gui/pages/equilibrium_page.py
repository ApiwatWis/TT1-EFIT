import numpy as np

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

from matplotlib.ticker import (
    MaxNLocator,
    LogLocator,
    NullLocator,
    FormatStrFormatter,
    LinearLocator,
    FixedLocator,
    FuncFormatter,
    NullFormatter,
    ScalarFormatter,
)

from core.weight import calc_sigma_preshot

# Plot font sizes (pt). Larger than the solver's draw_contourf
# defaults, which are re-applied here after each draw.
TITLE_FS = 16
LABEL_FS = 15
TICK_FS = 14

# Sidebar
SIDEBAR_WIDTH = 210
VALUE_COLOR = "#1565c0"
SIDEBAR_TITLE_PX = 17   # section titles (AXIS, OPTIMIZATION)
SIDEBAR_NAME_PX = 17    # static names (R axis [m], ...)
SIDEBAR_VALUE_PX = 18   # values

# Smaller fonts for the two plots in the bottom row
# (convergence / residual), which are short in height
BOTTOM_TITLE_FS = 12
BOTTOM_LABEL_FS = 11
BOTTOM_TICK_FS = 10

# Decimal places shown on tick labels (contour axes and colorbars)
DECIMALS = 2

# Target number of tick marks on every axis of every plot
N_TICKS = 5


class FixedDecimalFormatter(ScalarFormatter):
    """Scientific-notation formatter (single multiplier at the top)
    whose tick labels always show DECIMALS decimal places."""

    def __init__(self):
        super().__init__(useMathText=False)
        self.set_scientific(True)
        self.set_powerlimits((0, 0))

    def _set_format(self):
        self.format = f"%.{DECIMALS}f"


def fixed_decimals(axis):
    """Plain tick labels with exactly DECIMALS decimal places."""
    axis.set_major_formatter(FormatStrFormatter(f"%.{DECIMALS}f"))


def set_log_ticks(ax):
    """
    Log y-axis with readable values. Uses powers of ten (1e-4, 1e-3, ...)
    when the data spans enough decades; otherwise 1-2-5 values (2e-4,
    5e-4, ...); and as a last resort evenly spaced (geometric) values so
    something is always shown.
    """

    ymin, ymax = ax.get_ylim()
    lo = int(np.ceil(np.log10(ymin)))
    hi = int(np.floor(np.log10(ymax)))

    if hi - lo + 1 >= 3:
        # Decades only, thinned so there are at most N_TICKS
        stride = int(np.ceil((hi - lo + 1) / N_TICKS))
        ticks = 10.0 ** np.arange(hi, lo - 1, -stride)

    else:
        # 1-2-5 values inside the view range
        candidates = np.array([
            m * 10.0 ** p
            for p in range(int(np.floor(np.log10(ymin))), hi + 1)
            for m in (1, 2, 5)
        ])
        ticks = candidates[(candidates >= ymin) & (candidates <= ymax)]

        if len(ticks) < 3:
            # Narrow range: round values (e.g. 3.0e-4, 3.5e-4, ...)
            nice = MaxNLocator(
                nbins=N_TICKS - 1, steps=[1, 2, 5, 10]
            ).tick_values(ymin, ymax)
            ticks = nice[(nice >= ymin) & (nice <= ymax) & (nice > 0)]

        if len(ticks) < 2:
            ticks = np.geomspace(ymin, ymax, N_TICKS)

    def fmt(v, _):
        exp = int(np.floor(np.log10(v)))
        return f"{v / 10.0 ** exp:.2g}e{exp}"

    ax.yaxis.set_major_locator(FixedLocator(np.sort(ticks)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(fmt))
    ax.yaxis.set_minor_formatter(NullFormatter())


def limit_ticks(axis, log=False, integer=False):
    """Give an axis about N_TICKS major ticks and no minor ticks, so
    every plot shows the same amount of tick marks."""

    if log:
        axis.set_major_locator(LogLocator(base=10, numticks=N_TICKS))
    else:
        axis.set_major_locator(
            MaxNLocator(
                nbins=N_TICKS - 1,
                steps=[1, 2, 5, 10],
                integer=integer,
            )
        )

    axis.set_minor_locator(NullLocator())


class EquilibriumPage(QWidget):

    def __init__(self, solver):
        super().__init__()

        self.solver = solver
        self.build_ui()

    def export(self):
        if self.solver is None:
            return
        self.solver.save_geqdsk()

    def run_step(self, solver, time_edit):
        """
        Heavy part: set weights and run the single-step
        reconstruction. Contains no GUI calls, so it is safe to run
        in a worker thread.
        """
        self.solver = solver
        # --- setup automatic weights ---
        sigma = calc_sigma_preshot(self.solver)[0]
        sigma = [i for i in sigma]
        sigma[-2] *= 100.0 # scale weights of all GBPN
        sigma[-1] *= np.inf # scale weight of Ip
        self.solver.set_sigma(sigma, print_weights=True)

        self.solver.step_reconstruction(float(time_edit))

    def show_results(self):
        """GUI part: must run on the main thread, after run_step."""
        self.update_axis_values()
        self.update_plasma_parameters()
        self.update_optimization_values()
        self.update_plots()

    def set_solver(self, solver, time_edit):
        """Blocking convenience wrapper: run, then show results."""
        self.run_step(solver, time_edit)
        self.show_results()

    def update_axis_values(self):

        if self.solver is None:
            self.r_axis_label.setText("X")
            self.z_axis_label.setText("X")
            self.a_minor_label.setText("X")

        else:
            self.r_axis_label.setText(f"{self.solver.R_axis:.3f} ± {self.solver.R_err:.3f}")
            self.z_axis_label.setText(f"{self.solver.Z_axis:.3f} ± {self.solver.Z_err:.3f}")
            self.a_minor_label.setText(f"{self.solver.a_minor:.3f}")

    def update_plasma_parameters(self):

        if self.solver is None:
            self.beta_poloidal_label.setText("X")
            self.li_label.setText("X")
            self.Lambda_label.setText("X")

        else:
            self.beta_poloidal_label.setText(f"{self.solver.beta:.3f} ± {self.solver.beta_err:.3f}")
            self.li_label.setText(f"{self.solver.li:.3f} ± {self.solver.li_err:.3f}")
            self.Lambda_label.setText(f"{self.solver.Lambda:.3f} ± {self.solver.Lambda_err:.3f}")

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

            self.delta_psi_label.setText(f"{delta_psi:.3e}")
            self.convergence_label.setText("True" if converged else "False")
            self.iterations_label.setText(f"{self.solver.total_iteration}")
            self.residual_label.setText(f"{residual:.3e}")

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
        sidebar.setFixedWidth(SIDEBAR_WIDTH)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)

        # -------------------------------------------------
        # AXIS
        # -------------------------------------------------
        self.add_section_header(layout, "AXIS")

        self.r_axis_label = QLabel("X")
        self.z_axis_label = QLabel("X")
        self.a_minor_label = QLabel("X")

        self.add_item(layout, "R axis [m]", self.r_axis_label)
        self.add_item(layout, "Z axis [m]", self.z_axis_label)
        self.add_item(layout, "a minor [m]", self.a_minor_label)

        self.update_axis_values()

        # -------------------------------------------------
        # PLASMA PARAMETERS
        # -------------------------------------------------
        self.add_section_header(layout, "EQUILIBRIUM")

        self.beta_poloidal_label = QLabel("X")
        self.li_label = QLabel("X")
        self.Lambda_label = QLabel("X")

        self.add_item(layout, "βp", self.beta_poloidal_label)
        self.add_item(layout, "li", self.li_label)
        self.add_item(layout, "Λ", self.Lambda_label)

        self.update_plasma_parameters()

        # -------------------------------------------------
        # OPTIMIZATION
        # -------------------------------------------------
        self.add_section_header(layout, "OPTIMIZATION")

        self.delta_psi_label = QLabel("X")
        self.convergence_label = QLabel("X")
        self.iterations_label = QLabel("X")
        self.residual_label = QLabel("X")

        self.add_item(layout, "|Δψ|", self.delta_psi_label)
        self.add_item(layout, "Convergence", self.convergence_label)
        self.add_item(layout, "# iterations", self.iterations_label)
        self.add_item(layout, "Residual", self.residual_label)

        self.update_optimization_values()

        layout.addStretch()

        return sidebar

    def add_section_header(self, layout, text):
        """Section title followed by a separator line."""

        title = QLabel(text)
        title.setObjectName("sectionTitle")
        title.setStyleSheet(f"font-size: {SIDEBAR_TITLE_PX}px;")
        layout.addWidget(title)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Plain)
        line.setObjectName("axisLine")
        layout.addWidget(line)

    def add_item(self, layout, name, value_label):
        """Name on top, value (in accent colour) directly below it."""

        value_label.setAlignment(
            Qt.Alignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
        )
        value_label.setStyleSheet(
            f"color: {VALUE_COLOR}; font-weight: bold; "
            f"font-size: {SIDEBAR_VALUE_PX}px; background: transparent;"
        )

        item = QVBoxLayout()
        item.setSpacing(0)
        name_label = QLabel(name)
        name_label.setStyleSheet(f"font-size: {SIDEBAR_NAME_PX}px;")
        item.addWidget(name_label)
        item.addWidget(value_label)

        layout.addLayout(item)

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

        # Enough height that titles, tick values and axis labels fit
        self.delta_canvas.setMinimumHeight(180)
        self.residual_canvas.setMinimumHeight(180)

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
             self.solver.psi_total, "Poloidal Flux", r"$\psi$ [Wb/rad]"),
            (self.current_canvas, self.current_figure,
             self.solver.J_phi_scaled, "Current Density", r"$J_\phi$ [A/m$^2$]"),
            (self.pressure_canvas, self.pressure_figure,
             self.solver.plasma_pressure * self.solver.plasma.eV_J, "Pressure", r"$p$ [Pa]"),
            (self.psi_error_canvas, self.psi_error_figure,
             self.solver.sigma_psi, "Flux Uncertainty", r"$\sigma \psi$"),
            (self.current_error_canvas, self.current_error_figure,
             self.solver.sigma_J, "Current Uncertainty", r"$\sigma J_\phi$"),
            (self.pressure_error_canvas, self.pressure_error_figure,
             self.solver.sigma_pressure * self.solver.plasma.eV_J, "Pressure Uncertainty", r"$\sigma p$"),
        )

        for canvas, figure, values, title, contour_label in contour_plots:

            # Clear the whole figure (not just the axes) so the
            # old colorbar doesn't stick around next to the new one
            figure.clear()
            ax = figure.add_subplot(111)

            self.solver.draw_contourf(ax=ax, value=values, contour_label=contour_label)

            # --- readable fonts (override draw_contourf defaults) ---
            ax.set_title(title, fontsize=TITLE_FS)
            ax.tick_params(labelsize=TICK_FS)
            limit_ticks(ax.xaxis)
            limit_ticks(ax.yaxis)
            fixed_decimals(ax.xaxis)
            fixed_decimals(ax.yaxis)

            # Colorbar axes is the last axes added to the figure
            cbar_ax = figure.axes[-1]
            cbar_ax.tick_params(labelsize=TICK_FS)
            # Exactly N_TICKS evenly spaced ticks, including min and max
            cbar_ax.yaxis.set_major_locator(LinearLocator(numticks=N_TICKS))
            cbar_ax.yaxis.set_minor_locator(NullLocator())
            cbar_ax.yaxis.set_major_formatter(FixedDecimalFormatter())
            cbar_ax.yaxis.label.set_fontsize(LABEL_FS)
            cbar_ax.yaxis.get_offset_text().set_fontsize(TICK_FS)

            canvas.draw_idle()

        # -------------------------------------------------
        # Convergence / residual plots
        #
        # NOTE: again, swap these for your solver's actual
        # history attributes (expected to be simple sequences).
        # -------------------------------------------------

        convergence_plots = (
            (self.delta_canvas, self.delta_figure,
             self.solver.delta_psi_record, "Convergence", r"$|\Delta \psi|$"),
            (self.residual_canvas, self.residual_figure,
             self.solver.residual_record, "Residual", "Residual2"),
        )

        for canvas, figure, history, title, ylabel in convergence_plots:

            figure.clear()
            ax = figure.add_subplot(111)

            ax.plot(history, color='black')
            ax.set_title(title, fontsize=BOTTOM_TITLE_FS)
            ax.set_xlabel("Iteration", fontsize=BOTTOM_LABEL_FS)
            ax.set_ylabel(ylabel, fontsize=BOTTOM_LABEL_FS)
            ax.tick_params(labelsize=BOTTOM_TICK_FS)
            ax.set_yscale('log')

            limit_ticks(ax.xaxis, integer=True)

            set_log_ticks(ax)

            ax.axvline(self.solver.first_num_iteration, ls='--', color='red')

            canvas.draw_idle()

    def placeholder(self):

        frame = QFrame()
        frame.setFrameShape(QFrame.Box)
        frame.setMinimumSize(250, 150)

        return frame