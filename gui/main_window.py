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
)
from pathlib import Path
import shutil

from gui.pages.equilibrium_page import EquilibriumPage
from gui.pages.time_series_page import TimeSeriesPage
from core.EFIT import EFIT


#TODO: add loading bar in case of non-existing G_coils
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("TT-1 Equilibrium Reconstruction")
        self.resize(1400, 900)

        self.solver = None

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

    def export_reconstruction(self):
        """Dispatch export to the currently active page."""

        current_page = self.stack.currentWidget()

        if current_page is self.equilibrium_page:
            self.equilibrium_page.export()

        elif current_page is self.time_series_page:
            self.time_series_page.export()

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

        self.solver = EFIT(
            shot=shot,
            run=run
        )

        current_page = self.stack.currentWidget()

        if current_page is self.equilibrium_page:
            # Single time step reconstructs immediately at the given time
            self.equilibrium_page.set_solver(
                self.solver,
                self.time_edit.text()
            )

        else:
            # Time series runs the full discharge reconstruction
            # immediately, using the toolbar's Time step value
            self.time_series_page.set_solver(
                self.solver,
                self.time_step_edit.text()
            )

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


            /* ---------------------------------------------
               Export button
               --------------------------------------------- */

            #exportButton {
                min-width: 0px;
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
