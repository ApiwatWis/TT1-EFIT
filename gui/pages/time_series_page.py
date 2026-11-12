import numpy as np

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
    QMessageBox,
)

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.transforms import blended_transform_factory

from core.weight import calc_sigma_preshot


# ===========================================================
# SIGNAL DEFINITIONS
# ===========================================================

DISPLACEMENT_SIGNALS = (
    "R_axis",
    "Z_axis",
    "a_minor",
    "J_Rc",
    "J_Zc",
    "beta",
    "li",
    "Shafranov Lambda"
)

DIAGNOSTIC_SIGNALS = (
    *(f"FL{i}" for i in range(5)),
    *(f"GBP{i + 1}T" for i in range(12)),
    *(f"GBP{i + 1}N" for i in range(12)),
    "Ip",
)

SIGNAL_UNITS = {
    'R_axis': 'm',
    'Z_axis': 'm',
    'a_minor': 'm',
    'J_Rc': 'm',
    'J_Zc': 'm',
    **{f"FL{i}": "Wb" for i in range(5)},
    **{f"GBP{i+1}T": "T" for i in range(12)},
    **{f"GBP{i+1}N": "T" for i in range(12)},
    "Ip": "A",
}

ALL_SIGNALS = DISPLACEMENT_SIGNALS + DIAGNOSTIC_SIGNALS

# Plot font sizes (pt)
LABEL_FS = 13   # axis labels
TICK_FS = 12    # tick labels
LEGEND_FS = 11  # legends / RMSE text
CURSOR_FS = 12  # time cursor label

MIN_SIGNALS = 3
MAX_SIGNALS = 6


# ===========================================================
# ERROR SIGNAL MAPPING
# ===========================================================

ERROR_SIGNALS = {
    "R_axis": "R_err",
    "Z_axis": "Z_err",
    "J_Rc": "J_Rc_err",
    "J_Zc": "J_Zc_err",
    "beta": "beta_err",
    "li": "li_err",
    "Shafranov Lambda": "Lambda_err",
}

# error-bar signals without a fixed Y range (Y limits follow value +- error)
AUTOSCALE_ERROR_SIGNALS = ("beta", "li", "Shafranov Lambda")

# EFIT stores diagnostic series under suffixed keys:
#   solver.opt_signal[f"{name}_opt"]        -> model
#   solver.plasma_signal[f"{name}_plasma"]  -> measured
MODEL_SUFFIX = "_opt"
MEASURED_SUFFIX = "_plasma"


class TimeSeriesPage(QWidget):

    def __init__(self, solver=None):
        super().__init__()

        self.solver = solver

        self.selected_signals = list(
            ALL_SIGNALS[:MIN_SIGNALS]
        )

        self.axes = {}
        self.lines = {}
        self.cursor_lines = []
        self.cursor_label = None

        self.build_ui()

    # =====================================================
    # SOLVER / RUN
    # =====================================================

    def run_series(self, solver, time_step, save_geqdsk):
        """
        Heavy part: set weights and run the series reconstruction
        (saving HDF5). Contains no GUI calls, so it is safe to run
        in a worker thread.
        """

        self.solver = solver

        # Same weighting as the standalone script:
        #   sigma[-2] (all GBPN) x 100, sigma[-1] (Ip) x inf
        sigma = list(
            calc_sigma_preshot(self.solver)[0]
        )
        sigma[-2] *= 100.0
        sigma[-1] *= np.inf

        self.solver.set_sigma(
            sigma,
            print_weights=True,
        )

        self.solver.series_reconstruction(
            time_step=float(time_step),
            save_GEQDSK=save_geqdsk,
            save_hdf5=True,
        )

    def show_results(self):
        """GUI part: must run on the main thread, after run_series."""

        # Rebuild axes because the solver may have changed.
        self._rebuild_axes()

        self.update_plots()
        self._update_discharge_parameters()

    def set_solver(self, solver, time_step):
        """Blocking convenience wrapper: run, then show results."""

        self.run_series(
            solver,
            time_step,
            self.save_contour_checkbox.isChecked(),
        )
        self.show_results()

    # =====================================================
    # UI
    # =====================================================

    def build_ui(self):

        layout = QHBoxLayout(self)

        layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        # -------------------------------------------------
        # Sidebar
        # -------------------------------------------------

        layout.addWidget(
            self.create_sidebar()
        )

        # -------------------------------------------------
        # Main plot area
        # -------------------------------------------------

        self.main_layout = QVBoxLayout()

        layout.addLayout(
            self.main_layout,
            stretch=1,
        )

        self._build_plot_canvas()

    # =====================================================
    # SIDEBAR
    # =====================================================

    def create_sidebar(self):

        sidebar = QWidget()

        sidebar.setObjectName(
            "sidebar"
        )

        sidebar.setFixedWidth(
            340
        )

        # Larger text for everything in the sidebar
        sidebar.setStyleSheet("""
            QLabel { font-size: 17px; }
            #sectionTitle { font-size: 17px; }
            QCheckBox { font-size: 16px; }
            QListWidget { font-size: 16px; }
        """)

        layout = QVBoxLayout(
            sidebar
        )

        layout.setContentsMargins(
            16,
            16,
            16,
            16,
        )

        layout.setSpacing(
            10
        )

        # -------------------------------------------------
        # Save contour
        # -------------------------------------------------

        self.save_contour_checkbox = QCheckBox(
            "Save contour at each time step"
        )

        layout.addWidget(
            self.save_contour_checkbox
        )

        # -------------------------------------------------
        # Discharge parameters
        # -------------------------------------------------

        discharge_title = QLabel(
            "DISCHARGE PARAMETERS"
        )

        discharge_title.setObjectName(
            "sectionTitle"
        )

        layout.addWidget(
            discharge_title
        )

        discharge_line = QFrame()

        discharge_line.setFrameShape(
            QFrame.Shape.HLine
        )

        discharge_line.setFrameShadow(
            QFrame.Shadow.Plain
        )

        discharge_line.setObjectName(
            "axisLine"
        )

        layout.addWidget(
            discharge_line
        )

        discharge_grid = QGridLayout()

        discharge_grid.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        discharge_grid.setHorizontalSpacing(
            12
        )

        discharge_grid.setVerticalSpacing(
            6
        )

        # Peak Ip
        discharge_grid.addWidget(
            QLabel("Peak Ip [A]"),
            0,
            0,
        )

        self.peak_ip_label = QLabel(
            "X"
        )

        self.peak_ip_label.setAlignment(
            Qt.Alignment(
                Qt.AlignmentFlag.AlignRight
                | Qt.AlignmentFlag.AlignVCenter
            )
        )

        discharge_grid.addWidget(
            self.peak_ip_label,
            0,
            1,
        )

        # Duration
        discharge_grid.addWidget(
            QLabel("Duration [s]"),
            1,
            0,
        )

        self.duration_label = QLabel(
            "X"
        )

        self.duration_label.setAlignment(
            Qt.Alignment(
                Qt.AlignmentFlag.AlignRight
                | Qt.AlignmentFlag.AlignVCenter
            )
        )

        discharge_grid.addWidget(
            self.duration_label,
            1,
            1,
        )

        discharge_grid.setColumnStretch(
            0,
            0,
        )

        discharge_grid.setColumnStretch(
            1,
            1,
        )

        layout.addLayout(
            discharge_grid
        )

        # -------------------------------------------------
        # Signal picker
        # -------------------------------------------------

        signals_title = QLabel(
            f"SIGNALS ({MIN_SIGNALS}-{MAX_SIGNALS})"
        )

        signals_title.setObjectName(
            "sectionTitle"
        )

        layout.addWidget(
            signals_title
        )

        signals_line = QFrame()

        signals_line.setFrameShape(
            QFrame.Shape.HLine
        )

        signals_line.setFrameShadow(
            QFrame.Shadow.Plain
        )

        signals_line.setObjectName(
            "axisLine"
        )

        layout.addWidget(
            signals_line
        )

        self.signal_list = QListWidget()

        self.signal_list.setFixedHeight(
            220
        )

        for name in ALL_SIGNALS:

            item = QListWidgetItem(
                name
            )

            item.setFlags(
                item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
            )

            item.setCheckState(
                Qt.CheckState.Checked
                if name in self.selected_signals
                else Qt.CheckState.Unchecked
            )

            self.signal_list.addItem(
                item
            )

        self.signal_list.itemChanged.connect(
            self._on_signal_selection_changed
        )

        layout.addWidget(
            self.signal_list
        )

        layout.addStretch()

        return sidebar

    # =====================================================
    # SIGNAL SELECTION
    # =====================================================

    def _on_signal_selection_changed(
        self,
        changed_item,
    ):

        checked = [
            self.signal_list.item(i).text()
            for i in range(
                self.signal_list.count()
            )
            if (
                self.signal_list.item(i)
                .checkState()
                == Qt.CheckState.Checked
            )
        ]

        # Enforce 4-6 selected signals.
        if (
            len(checked) > MAX_SIGNALS
            or len(checked) < MIN_SIGNALS
        ):

            self.signal_list.blockSignals(
                True
            )

            if (
                changed_item.checkState()
                == Qt.CheckState.Checked
            ):

                changed_item.setCheckState(
                    Qt.CheckState.Unchecked
                )

            else:

                changed_item.setCheckState(
                    Qt.CheckState.Checked
                )

            self.signal_list.blockSignals(
                False
            )

            return

        self.selected_signals = checked

        self._rebuild_axes()

        self.update_plots()

    # =====================================================
    # MATPLOTLIB CANVAS
    # =====================================================

    def _build_plot_canvas(self):

        self.plot_figure = Figure(
            figsize=(8, 8),
            constrained_layout=True,
        )

        self.plot_canvas = FigureCanvasQTAgg(
            self.plot_figure
        )

        self.main_layout.addWidget(
            self.plot_canvas
        )

        self._rebuild_axes()

        self.plot_canvas.mpl_connect(
            "motion_notify_event",
            self._on_mouse_move,
        )

    # =====================================================
    # CREATE / REBUILD AXES
    # =====================================================

    def _rebuild_axes(self):
        """
        Rebuild all stacked subplots.

        R_axis / J_Rc:
            value + R_err / J_Rc_err error bars
            fixed Y range: 0.45 -> 0.85
            vessel-center horizontal line

        Z_axis / J_Zc:
            value + Z_err / J_Zc_err error bars
            fixed Y range: -0.2 -> 0.2
            vessel-center horizontal line

        Diagnostic signals:
            model + measured + RMSE %

        Other displacement signals:
            single black .- line
        """

        self.plot_figure.clear()

        self.axes = {}
        self.lines = {}
        self.cursor_lines = []
        self.cursor_label = None

        n = len(
            self.selected_signals
        )

        if n == 0:

            self.plot_canvas.draw_idle()

            return

        shared_ax = None

        for i, name in enumerate(
            self.selected_signals
        ):

            # -------------------------------------------------
            # Create subplot
            # -------------------------------------------------

            ax = self.plot_figure.add_subplot(
                n,
                1,
                i + 1,
                sharex=shared_ax,
            )

            if shared_ax is None:

                shared_ax = ax

            # -------------------------------------------------
            # Labels / ticks
            # -------------------------------------------------

            unit = SIGNAL_UNITS.get(name)

            ylabel = f"{name}\n[{unit}]" if unit else name

            ax.set_ylabel(
                ylabel,
                fontsize=LABEL_FS,
            )

            ax.tick_params(
                labelsize=TICK_FS
            )

            if i < n - 1:

                ax.tick_params(
                    labelbottom=False
                )

            else:

                ax.set_xlabel(
                    "Time [s]",
                    fontsize=LABEL_FS,
                )

            # =================================================
            # R_axis / Z_axis
            # =================================================

            if name in ERROR_SIGNALS:

                container = ax.errorbar(
                    [],
                    [],
                    yerr=[],
                    fmt=".-",
                    color="black",
                    linewidth=1,
                    markersize=3,
                    capsize=2,
                )

                self.lines[name] = {
                    "type": "errorbar",
                    "container": container,
                    "error": ERROR_SIGNALS[name],
                }

                # -------------------------------------------------
                # R axis
                # -------------------------------------------------

                if name in ("R_axis", "J_Rc"):

                    ax.set_ylim(
                        0.65 - 0.2,
                        0.65 + 0.2,
                    )

                    ax.axhline(
                        0.65,
                        label="vessel_center",
                        color="gray",
                        linestyle="--",
                        linewidth=1,
                    )

                # -------------------------------------------------
                # Z axis
                # -------------------------------------------------

                elif name in ("Z_axis", "J_Zc"):

                    ax.set_ylim(
                        -0.2,
                        0.2,
                    )

                    ax.axhline(
                        0.0,
                        label="vessel_center",
                        color="gray",
                        linestyle="--",
                        linewidth=1,
                    )

            # =================================================
            # Diagnostic signal
            # =================================================

            elif name in DIAGNOSTIC_SIGNALS:

                # -------------------------------------------------
                # Model
                # -------------------------------------------------

                (model_line,) = ax.plot(
                    [],
                    [],
                    ".-",
                    color="black",
                    linewidth=1,
                    markersize=3,
                    label="model",
                )

                # -------------------------------------------------
                # Measured
                # -------------------------------------------------

                (measured_line,) = ax.plot(
                    [],
                    [],
                    ".--",
                    color="tab:red",
                    linewidth=1,
                    markersize=3,
                    alpha=0.6,
                    label="measured",
                )

                # -------------------------------------------------
                # RMSE legend entry
                # -------------------------------------------------

                (rmse_line,) = ax.plot(
                    [],
                    [],
                    linestyle="None",
                    marker=None,
                    label="RMSE: --",
                )

                self.lines[name] = {
                    "type": "diagnostic",
                    "model": model_line,
                    "measured": measured_line,
                    "rmse": rmse_line,
                }

                ax.legend(
                    fontsize=LEGEND_FS,
                    loc="upper right",
                    frameon=False,
                )

            # =================================================
            # Other displacement signals
            # =================================================

            else:

                (line,) = ax.plot(
                    [],
                    [],
                    ".-",
                    color="black",
                    linewidth=1,
                    markersize=3,
                )

                self.lines[name] = {
                    "type": "line",
                    "line": line,
                }

            # -------------------------------------------------
            # Store axis
            # -------------------------------------------------

            self.axes[name] = ax

            # -------------------------------------------------
            # Mouse cursor
            # -------------------------------------------------

            cursor = ax.axvline(
                0,
                color="grey",
                linewidth=0.8,
                alpha=0.0,
            )

            self.cursor_lines.append(
                cursor
            )

        # -----------------------------------------------------
        # Hover time label, anchored above the top-most panel.
        # x follows data coordinates (time); y is pinned to the
        # top of that axes regardless of its y-scale.
        # -----------------------------------------------------

        top_ax = self.axes[self.selected_signals[0]]

        label_transform = blended_transform_factory(
            top_ax.transData,
            top_ax.transAxes,
        )

        self.cursor_label = top_ax.text(
            0,
            1.04,
            "",
            transform=label_transform,
            fontsize=CURSOR_FS,
            color="dimgray",
            ha="center",
            va="bottom",
            alpha=0.0,
        )

        # -----------------------------------------------------
        # Fixed X-axis range
        # -----------------------------------------------------

        if self.solver is not None:

            for ax in self.axes.values():

                ax.set_xlim(
                    self.solver.t1,
                    self.solver.t2,
                )

        self.plot_canvas.draw_idle()

    # =====================================================
    # UPDATE PLOTS
    # =====================================================

    def update_plots(self):
        """
        Update all selected signals.

        X-axis:
            Fixed to solver.t1 -> solver.t2.

        R_axis:
            R_err error bars.

        Z_axis:
            Z_err error bars.

        Diagnostics:
            Model + measured + RMSE percentage.

        Other displacement signals:
            Black .- line.
        """

        if self.solver is None:

            return

        if not hasattr(
            self.solver,
            "plasma_disp",
        ):

            return

        if "time" not in self.solver.plasma_disp:

            return

        time = np.asarray(
            self.solver.plasma_disp[
                "time"
            ]
        )

        for name in self.selected_signals:

            ax = self.axes.get(
                name
            )

            if ax is None:

                continue

            plot_info = self.lines[
                name
            ]

            plot_type = plot_info[
                "type"
            ]

            # =================================================
            # R_axis / Z_axis
            # =================================================

            if plot_type == "errorbar":

                y = np.asarray(
                    self.solver.plasma_disp[
                        name
                    ]
                )

                error_name = plot_info[
                    "error"
                ]

                yerr = np.asarray(
                    self.solver.plasma_disp[
                        error_name
                    ]
                )

                if name in AUTOSCALE_ERROR_SIGNALS:

                    # non-finite errors (failed covariance) -> no bar
                    yerr_ok = np.isfinite(yerr)
                    yerr_draw = np.where(yerr_ok, yerr, np.nan)
                    yerr_lim = np.where(yerr_ok, yerr, 0.0)

                    if np.isfinite(y).any():

                        lo = np.nanmin(y - yerr_lim)
                        hi = np.nanmax(y + yerr_lim)
                        pad = 0.05 * (hi - lo) if hi > lo else 0.1

                        ax.set_ylim(lo - pad, hi + pad)

                    yerr = yerr_draw

                self._update_errorbar(
                    plot_info,
                    time,
                    y,
                    yerr,
                )

                # Do NOT autoscale Y for R_axis / Z_axis.
                ax.relim()

                ax.autoscale_view(
                    scalex=False,
                    scaley=False,
                )

            # =================================================
            # Diagnostic
            # =================================================

            elif plot_type == "diagnostic":

                model = np.asarray(
                    self.solver.opt_signal[
                        name + MODEL_SUFFIX
                    ]
                )

                measured = np.asarray(
                    self.solver.plasma_signal[
                        name + MEASURED_SUFFIX
                    ]
                )

                # -------------------------------------------------
                # Model
                # -------------------------------------------------

                plot_info[
                    "model"
                ].set_data(
                    time,
                    model,
                )

                # -------------------------------------------------
                # Measured
                # -------------------------------------------------

                plot_info[
                    "measured"
                ].set_data(
                    time,
                    measured,
                )

                # -------------------------------------------------
                # RMSE %
                # -------------------------------------------------

                rmse_percent = (
                    self._calculate_rmse_percent(
                        model,
                        measured,
                    )
                )

                plot_info[
                    "rmse"
                ].set_label(
                    f"RMSE: {rmse_percent:.2f}%"
                )

                # -------------------------------------------------
                # Rebuild legend
                # -------------------------------------------------

                ax.legend(
                    fontsize=LEGEND_FS,
                    loc="upper right",
                    frameon=False,
                )

                ax.relim()

                ax.autoscale_view(
                    scalex=False,
                    scaley=True,
                )

            # =================================================
            # Other displacement signals
            # =================================================

            elif plot_type == "line":

                y = np.asarray(
                    self.solver.plasma_disp[
                        name
                    ]
                )

                plot_info[
                    "line"
                ].set_data(
                    time,
                    y,
                )

                ax.relim()

                ax.autoscale_view(
                    scalex=False,
                    scaley=True,
                )

            # -------------------------------------------------
            # X-axis always fixed.
            # -------------------------------------------------

            ax.set_xlim(
                self.solver.t1,
                self.solver.t2,
            )

        self.plot_canvas.draw_idle()

    # =====================================================
    # RMSE CALCULATION
    # =====================================================

    @staticmethod
    def _calculate_rmse_percent(
        model,
        measured,
    ):
        """
        Calculate RMSE percentage relative to the measured
        signal RMS.

        RMSE:
            sqrt(mean((model - measured)^2))

        Measured RMS:
            sqrt(mean(measured^2))

        RMSE %:
            RMSE / measured_RMS * 100
        """

        model = np.asarray(
            model,
            dtype=float,
        )

        measured = np.asarray(
            measured,
            dtype=float,
        )

        if model.size == 0 or measured.size == 0:

            return np.nan

        if model.shape != measured.shape:

            raise ValueError(
                "Model and measured signals must "
                "have the same shape for RMSE calculation."
            )

        # -------------------------------------------------
        # RMSE
        # -------------------------------------------------

        rmse = np.sqrt(
            np.mean(
                (model - measured) ** 2
            )
        )

        # -------------------------------------------------
        # Measured RMS
        # -------------------------------------------------

        measured_rms = np.sqrt(
            np.mean(
                measured ** 2
            )
        )

        # -------------------------------------------------
        # Prevent division by zero.
        # -------------------------------------------------

        if measured_rms == 0:

            return np.nan

        return (
            rmse
            / measured_rms
        ) * 100.0

    # =====================================================
    # ERRORBAR UPDATE
    # =====================================================

    @staticmethod
    def _update_errorbar(
        plot_info,
        x,
        y,
        yerr,
    ):
        """
        Update an existing Matplotlib errorbar.
        """

        container = plot_info[
            "container"
        ]

        # -------------------------------------------------
        # Main line / markers
        # -------------------------------------------------

        data_line = container.lines[0]

        if data_line is not None:

            data_line.set_data(
                x,
                y,
            )

        # -------------------------------------------------
        # Error-bar caps
        # -------------------------------------------------

        caplines = container.lines[1]

        for capline in caplines:

            capline.set_data(
                x,
                y,
            )

        # -------------------------------------------------
        # Error-bar vertical segments
        # -------------------------------------------------

        barlinecols = container.lines[2]

        if barlinecols:

            bar_collection = barlinecols[0]

            segments = np.stack(
                (
                    np.column_stack(
                        (
                            x,
                            y - yerr,
                        )
                    ),
                    np.column_stack(
                        (
                            x,
                            y + yerr,
                        )
                    ),
                ),
                axis=1,
            )

            bar_collection.set_segments(
                segments
            )

    # =====================================================
    # MOUSE CURSOR
    # =====================================================

    def _on_mouse_move(
        self,
        event,
    ):

        if event.inaxes not in self.axes.values():

            for cursor in self.cursor_lines:

                cursor.set_alpha(
                    0.0
                )

            if self.cursor_label is not None:

                self.cursor_label.set_alpha(
                    0.0
                )

            self.plot_canvas.draw_idle()

            return

        if event.xdata is None:

            return

        for cursor in self.cursor_lines:

            cursor.set_xdata(
                [
                    event.xdata,
                    event.xdata,
                ]
            )

            cursor.set_alpha(
                0.6
            )

        if self.cursor_label is not None:

            self.cursor_label.set_x(
                event.xdata
            )

            self.cursor_label.set_text(
                f"t = {event.xdata:.4f} s"
            )

            self.cursor_label.set_alpha(
                0.9
            )

        self.plot_canvas.draw_idle()

    # =====================================================
    # DISCHARGE PARAMETERS
    # =====================================================

    def _update_discharge_parameters(self):

        if (
            self.solver is None
            or not hasattr(
                self.solver,
                "plasma_disp",
            )
        ):

            return

        time = np.asarray(
            self.solver.plasma_disp[
                "time"
            ]
        )

        # -------------------------------------------------
        # Peak Ip
        # -------------------------------------------------

        if (
            hasattr(
                self.solver,
                "plasma_signal",
            )
            and "Ip" + MEASURED_SUFFIX
            in self.solver.plasma_signal
        ):

            ip_array = np.asarray(
                self.solver.plasma_signal[
                    "Ip" + MEASURED_SUFFIX
                ]
            )

            if ip_array.size:

                self.peak_ip_label.setText(
                    f"{np.max(np.abs(ip_array)):.3e}"
                )

        # -------------------------------------------------
        # Duration
        # -------------------------------------------------

        if time.size:

            duration = (
                time[-1]
                - time[0]
            )

            self.duration_label.setText(
                f"{duration:.4f}"
            )