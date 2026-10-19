from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QButtonGroup,
    QStackedWidget,
    QFileDialog,
    QMessageBox,
    QDialog,
    QFormLayout,
    QDialogButtonBox,
    QProgressBar,
)
from PySide6.QtCore import Qt, QThread, Signal
from pathlib import Path
import shutil

import numpy as np

from gui.pages.equilibrium_page import EquilibriumPage
from gui.pages.time_series_page import TimeSeriesPage
from core.EFIT import EFIT


class LoadingPopup(QDialog):
    """Small non-modal popup (no window dimming) with a progress bar."""

    def __init__(self, parent, text="Loading...", show_bar=True):
        super().__init__(parent)

        self.setWindowTitle("Loading")
        self.setModal(False)
        self.setWindowFlags(
            Qt.Dialog
            | Qt.CustomizeWindowHint
            | Qt.WindowTitleHint
            | Qt.WindowStaysOnTopHint
        )

        layout = QVBoxLayout(self)

        self.label = QLabel(text)
        self.label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.label)

        # Range (0, 0) = indeterminate "busy" bar until steps start
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setTextVisible(False)
        self.bar.setVisible(show_bar)
        layout.addWidget(self.bar)

        self.setFixedSize(280, 100 if show_bar else 70)

        # Center over the main window
        center = parent.geometry().center()
        self.move(
            center.x() - self.width() // 2,
            center.y() - self.height() // 2,
        )

    def set_progress(self, done, total):
        if total <= 0:
            return

        self.bar.setRange(0, total)
        self.bar.setValue(min(done, total))

        if done >= total:
            # Loop finished; the solver is now writing files
            self.label.setText("Saving...")
        else:
            self.label.setText(f"Time step {done} / {total}")


class SingleStepWorker(QThread):
    """Builds the solver and runs the single-step reconstruction off
    the GUI thread so the loading popup stays responsive."""

    succeeded = Signal()
    failed = Signal(str)

    def __init__(self, page, shot, run, time_value):
        super().__init__()
        self.page = page
        self.shot = shot
        self.run_number = run
        self.time_value = time_value
        self.solver = None

    def run(self):
        try:
            self.solver = EFIT(shot=self.shot, run=self.run_number)
            self.page.run_step(self.solver, self.time_value)
        except Exception as e:
            self.failed.emit(str(e))
        else:
            self.succeeded.emit()


class SeriesWorker(QThread):
    """Builds the solver and runs the time-series reconstruction off
    the GUI thread so the loading popup stays responsive."""

    progress = Signal(int, int)
    succeeded = Signal()
    failed = Signal(str)

    def __init__(self, page, shot, run, time_step, save_geqdsk):
        super().__init__()
        self.page = page
        self.shot = shot
        self.run_number = run
        self.time_step = time_step
        self.save_geqdsk = save_geqdsk
        self.solver = None

    def run(self):
        try:
            solver = EFIT(shot=self.shot, run=self.run_number)
            self.solver = solver

            # Number of steps series_reconstruction will run
            # (same time grid it builds internally)
            t1, t2 = solver.tt1.get_discharge_time()
            total = len(np.arange(t1, t2, float(self.time_step)))
            done = 0

            self.progress.emit(0, total)

            # Count completed steps by wrapping step_reconstruction on
            # this instance only; EFIT itself is not modified.
            original_step = solver.step_reconstruction

            def counting_step(*args, **kwargs):
                nonlocal done
                result = original_step(*args, **kwargs)
                done += 1
                self.progress.emit(done, total)
                return result

            solver.step_reconstruction = counting_step

            try:
                self.page.run_series(
                    solver, self.time_step, self.save_geqdsk
                )
            finally:
                # Remove the wrapper; back to the class method
                del solver.step_reconstruction

        except Exception as e:
            self.failed.emit(str(e))
        else:
            self.succeeded.emit()


#TODO: add loading bar in case of non-existing G_coils
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("TT-1 Equilibrium Reconstruction")
        self.resize(1400, 900)

        self.solver = None
        # Time series exports saved by Load, keyed by (shot, run)
        self.series_saved = {}

        self.build_ui()
        self.apply_style()

    def import_imas_files(self):
        """Import IMAS files into data_io/exp_data/<shot>/<run>/."""

        # -----------------------------
        # Shot / Run dialog
        # -----------------------------
        dialog = QDialog(self)
        dialog.setWindowTitle("Import IMAS Data")

        layout = QFormLayout(dialog)

        shot_edit = QLineEdit()
        run_edit = QLineEdit()

        layout.addRow("Shot Number:", shot_edit)
        layout.addRow("Run Number:", run_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec() != QDialog.Accepted:
            return

        shot = shot_edit.text().strip()
        run = run_edit.text().strip()

        if not shot or not run:
            QMessageBox.warning(
                self,
                "Missing Information",
                "Please enter both Shot Number and Run Number."
            )
            return

        # -----------------------------
        # Select IMAS files
        # -----------------------------
        source_files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select IMAS Data Files",
            "",
            "All Files (*)"
        )

        if not source_files:
            return

        # -----------------------------
        # Destination folder
        # -----------------------------
        project_root = Path(__file__).resolve().parents[1]

        destination = (
            project_root /
            "data_io" /
            "exp_data" /
            shot /
            run
        )

        try:
            if destination.exists():
                reply = QMessageBox.question(
                    self,
                    "Overwrite Existing Data?",
                    f"Experimental data for Shot {shot}, Run {run} already exists.\n\n"
                    "Do you want to replace it?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )

                if reply == QMessageBox.No:
                    return

                shutil.rmtree(destination)

            destination.mkdir(parents=True, exist_ok=True)

            for file in source_files:
                shutil.copy2(file, destination)

            QMessageBox.information(
                self,
                "Import Complete",
                f"{len(source_files)} files imported successfully."
            )

        except Exception as e:
            QMessageBox.critical(
                self,
                "Import Failed",
                str(e)
            )

    def project_root(self):
        return Path(__file__).resolve().parents[1]

    def export_reconstruction(self):
        """Dispatch export to the currently active page."""

        if self.solver is None:
            QMessageBox.warning(
                self,
                "Nothing to Export",
                "Please load a reconstruction first."
            )
            return

        current_page = self.stack.currentWidget()

        if current_page is self.equilibrium_page:
            shot_dir = Path(
                "results", "shots", self.shot_edit.text().strip()
            ).resolve()

            try:
                self.equilibrium_page.export()
            except Exception as e:
                QMessageBox.critical(self, "Export Failed", str(e))
                return

            QMessageBox.information(
                self,
                "Export Complete",
                f"GEQDSK exported successfully.\n\nSaved to:\n{shot_dir / 'geqdsk'}"
            )

        else:
            # Time series is saved automatically on Load; look up
            # by the shot / run currently typed in the toolbar
            shot = self.shot_edit.text().strip()
            run = self.run_edit.text().strip()
            saved_message = self.series_saved.get((shot, run))

            if saved_message is None:
                QMessageBox.information(
                    self,
                    "Not Saved Yet",
                    f"Shot {shot}, Run {run} has not been saved yet. "
                    "Click Load to run the time series reconstruction "
                    "and save the HDF5 file."
                )
            else:
                QMessageBox.information(
                    self,
                    "Already Saved",
                    f"Shot {shot}, Run {run} is already saved.\n\n"
                    + saved_message
                )

    def build_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        # -------------------------------------------------
        # Title
        # -------------------------------------------------

        title = QLabel("TT-1 EQUILIBRIUM ANALYSIS")
        title.setObjectName("title")

        main_layout.addWidget(title)

        # -------------------------------------------------
        # Mode selector
        # -------------------------------------------------

        main_layout.addLayout(
            self.create_mode_selector()
        )

        # -------------------------------------------------
        # Top toolbar
        # -------------------------------------------------

        main_layout.addLayout(
            self.create_toolbar()
        )

        # -------------------------------------------------
        # Main content
        # -------------------------------------------------

        self.equilibrium_page = EquilibriumPage(
            solver=self.solver
        )

        self.time_series_page = TimeSeriesPage(
            solver=self.solver
        )

        self.stack = QStackedWidget()

        self.stack.addWidget(self.equilibrium_page)
        self.stack.addWidget(self.time_series_page)

        main_layout.addWidget(
            self.stack,
            stretch=1
        )

        # setChecked(True) above doesn't emit clicked, so the toolbar
        # field visibility needs to be set explicitly for the initial mode
        self.set_mode(self.equilibrium_page)

    # =====================================================
    # MODE SELECTOR
    # =====================================================

    def create_mode_selector(self):

        layout = QHBoxLayout()

        layout.setContentsMargins(
            0,
            0,
            0,
            0
        )

        layout.setSpacing(0)

        # -------------------------------------------------
        # Buttons
        # -------------------------------------------------

        self.single_step_button = QPushButton(
            "SINGLE TIME STEP"
        )

        self.time_series_button = QPushButton(
            "TIME SERIES"
        )

        self.single_step_button.setObjectName(
            "modeButton"
        )

        self.time_series_button.setObjectName(
            "modeButton"
        )

        self.single_step_button.setCheckable(
            True
        )

        self.time_series_button.setCheckable(
            True
        )

        # -------------------------------------------------
        # Exclusive selection
        # -------------------------------------------------

        self.mode_group = QButtonGroup(self)

        self.mode_group.setExclusive(True)

        self.mode_group.addButton(
            self.single_step_button
        )

        self.mode_group.addButton(
            self.time_series_button
        )

        # -------------------------------------------------
        # Initial mode
        # -------------------------------------------------

        self.single_step_button.setChecked(
            True
        )

        self.single_step_button.clicked.connect(
            lambda: self.set_mode(self.equilibrium_page)
        )

        self.time_series_button.clicked.connect(
            lambda: self.set_mode(self.time_series_page)
        )

        # -------------------------------------------------
        # Layout
        # -------------------------------------------------

        layout.addStretch()

        layout.addWidget(
            self.single_step_button
        )

        layout.addWidget(
            self.time_series_button
        )

        layout.addStretch()

        return layout

    def set_mode(self, page):
        """
        Switch the visible page and show/hide the toolbar fields
        that are only relevant to one mode: Time for single time
        step, Time step for time series.
        """

        self.stack.setCurrentWidget(page)

        is_single_step = (page is self.equilibrium_page)

        self.time_label.setVisible(is_single_step)
        self.time_edit.setVisible(is_single_step)

        self.time_step_label.setVisible(not is_single_step)
        self.time_step_edit.setVisible(not is_single_step)

    def load_reconstruction(self):

        shot = int(self.shot_edit.text())
        run = int(self.run_edit.text())

        current_page = self.stack.currentWidget()

        if current_page is self.equilibrium_page:
            # Single time step: run in a worker thread so the popup
            # (no progress bar) is shown while it reconstructs
            self.load_button.setEnabled(False)
            self.busy_dialog = LoadingPopup(self, show_bar=False)
            self.busy_dialog.show()

            self.single_worker = SingleStepWorker(
                self.equilibrium_page,
                shot,
                run,
                self.time_edit.text(),
            )
            self.single_worker.succeeded.connect(self.on_single_done)
            self.single_worker.failed.connect(self.on_series_failed)
            self.single_worker.start()
            return

        # Time series: run in a worker thread so the popup is shown
        # and stays responsive while the reconstruction runs
        self.load_button.setEnabled(False)
        self.busy_dialog = LoadingPopup(self)
        self.busy_dialog.show()

        self.series_worker = SeriesWorker(
            self.time_series_page,
            shot,
            run,
            self.time_step_edit.text(),
            self.time_series_page.save_contour_checkbox.isChecked(),
        )
        self.series_worker.progress.connect(self.busy_dialog.set_progress)
        self.series_worker.succeeded.connect(self.on_series_done)
        self.series_worker.failed.connect(self.on_series_failed)
        self.series_worker.start()

    def on_single_done(self):

        self.busy_dialog.close()
        self.load_button.setEnabled(True)

        self.solver = self.single_worker.solver

        # Plotting must happen on the GUI thread
        self.equilibrium_page.show_results()

    def on_series_done(self):

        worker = self.series_worker

        self.busy_dialog.close()
        self.load_button.setEnabled(True)

        self.solver = worker.solver

        # Plotting must happen on the GUI thread
        self.time_series_page.show_results()

        shot = str(worker.shot)
        run = str(worker.run_number)
        shot_dir = Path("results", "shots", shot).resolve()

        message = (
            "HDF5 saved successfully.\n\n"
            f"Saved to:\n{shot_dir / 'hdf5'}"
        )
        if worker.save_geqdsk:
            message += f"\n\nGEQDSK files saved to:\n{shot_dir / 'geqdsk'}"

        self.series_saved[(shot, run)] = message
        QMessageBox.information(self, "Load Complete", message)

    def on_series_failed(self, error):

        self.busy_dialog.close()
        self.load_button.setEnabled(True)

        QMessageBox.critical(self, "Load Failed", error)

    # =====================================================
    # TOP TOOLBAR
    # =====================================================

    def create_toolbar(self):

        layout = QHBoxLayout()

        # -------------------------------------------------
        # Shot
        # -------------------------------------------------

        layout.addWidget(
            QLabel("Shot")
        )

        self.shot_edit = QLineEdit("4398")

        layout.addWidget(
            self.shot_edit
        )

        # -------------------------------------------------
        # Run
        # -------------------------------------------------

        layout.addWidget(
            QLabel("Run")
        )

        self.run_edit = QLineEdit("1003")

        layout.addWidget(
            self.run_edit
        )

        # -------------------------------------------------
        # Time
        # -------------------------------------------------

        self.time_label = QLabel("Time [s]")

        layout.addWidget(
            self.time_label
        )

        self.time_edit = QLineEdit("0.360")

        layout.addWidget(
            self.time_edit
        )

        # -------------------------------------------------
        # Time step (time series mode only)
        # -------------------------------------------------

        self.time_step_label = QLabel("Time step [s]")

        layout.addWidget(
            self.time_step_label
        )

        self.time_step_edit = QLineEdit("0.002")

        layout.addWidget(
            self.time_step_edit
        )

        # Push buttons to the right
        layout.addStretch()

        # -------------------------------------------------
        # Load
        # -------------------------------------------------

        self.load_button = QPushButton(
            "Load"
        )

        self.load_button.setObjectName(
            "loadButton"
        )

        self.load_button.clicked.connect(
            self.load_reconstruction
        )

        layout.addWidget(
            self.load_button
        )

        # -------------------------------------------------
        # Import
        # -------------------------------------------------

        self.import_button = QPushButton("Import")
        self.import_button.setObjectName("importButton")
        self.import_button.clicked.connect(self.import_imas_files)

        layout.addWidget(self.import_button)

        # -------------------------------------------------
        # Export
        # -------------------------------------------------

        self.export_button = QPushButton(
            "Export"
        )

        self.export_button.setObjectName(
            "exportButton"
        )

        self.export_button.clicked.connect(self.export_reconstruction)

        layout.addWidget(
            self.export_button
        )

        return layout

    # =====================================================
    # STYLE
    # =====================================================

    def apply_style(self):

        self.setStyleSheet("""

            /* ---------------------------------------------
               Main application
               --------------------------------------------- */

            QMainWindow {
                background: white;
            }

            QWidget {
                background: white;
                color: #333333;
                font-family: Arial;
                font-size: 13px;
            }


            /* ---------------------------------------------
               Application title
               --------------------------------------------- */

            #title {
                font-size: 22px;
                font-weight: bold;
                color: #222222;
                padding: 10px 0px;
            }


            /* ---------------------------------------------
               Mode selector
               --------------------------------------------- */

            #modeButton {
                background: transparent;
                border: none;
                border-bottom: 2px solid transparent;

                padding: 8px 18px;

                color: #888888;

                font-size: 13px;
                font-weight: bold;
            }

            #modeButton:hover {
                color: #444444;
            }

            #modeButton:checked {
                color: #222222;
                border-bottom: 2px solid #222222;
            }


            /* ---------------------------------------------
               Text fields
               --------------------------------------------- */

            QLineEdit {
                background: white;

                border: 1px solid #d5d5d5;

                padding: 7px 10px;

                min-width: 80px;

                font-size: 14px;
            }

            QLineEdit:focus {
                border: 1px solid #999999;
            }


            /* ---------------------------------------------
               General buttons
               --------------------------------------------- */

            QPushButton {
                background: white;

                border: 1px solid #d5d5d5;

                padding: 9px 24px;

                font-size: 14px;
            }


            /* ---------------------------------------------
               Load button
               --------------------------------------------- */

            #loadButton {
                background: #202020;

                color: white;

                border: 1px solid #202020;

                font-weight: bold;
            }


            #loadButton:hover {
                background: #3a3a3a;
                border: 1px solid #3a3a3a;
            }

            #loadButton:pressed {
                background: #000000;
                border: 1px solid #000000;
                padding-top: 11px;
                padding-bottom: 7px;
            }


            /* ---------------------------------------------
               Import / Export buttons
               --------------------------------------------- */

            #exportButton {
                min-width: 0px;
            }

            #importButton:hover,
            #exportButton:hover {
                background: #f2f2f2;
                border: 1px solid #aaaaaa;
            }

            #importButton:pressed,
            #exportButton:pressed {
                background: #dcdcdc;
                border: 1px solid #888888;
                padding-top: 11px;
                padding-bottom: 7px;
            }


            /* ---------------------------------------------
               Sidebar
               --------------------------------------------- */

            #sidebar {
                background: #f7f7f7;

                border-right: 1px solid #dddddd;
            }


            /* Plain text inside sidebar */

            #sidebar QLabel {
                background: transparent;

                border: none;

                color: #444444;
            }


            /* ---------------------------------------------
               Sidebar section title
               --------------------------------------------- */

            #sectionTitle {
                background: transparent;

                border: none;

                color: #555555;

                font-weight: bold;
            }


            /* ---------------------------------------------
               Axis separator
               --------------------------------------------- */

            #axisLine {
                color: #d5d5d5;

                background: #d5d5d5;

                min-height: 1px;
                max-height: 1px;
            }


            /* ---------------------------------------------
               Signal list (time series sidebar)
               --------------------------------------------- */

            QListWidget {
                background: white;

                border: 1px solid #d5d5d5;

                font-size: 12px;
            }

        """)