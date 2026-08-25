from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QFrame,
    QButtonGroup,
)

from gui.pages.equilibrium_page import EquilibriumPage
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

        content_layout = QHBoxLayout()

        # Sidebar
        content_layout.addWidget(
            self.create_sidebar()
        )

        # Equilibrium page
        self.page = EquilibriumPage(
            solver=self.solver
        )

        content_layout.addWidget(
            self.page,
            stretch=1
        )

        main_layout.addLayout(
            content_layout
        )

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

    def load_reconstruction(self):

        shot = int(self.shot_edit.text())
        run = int(self.run_edit.text())

        self.solver = EFIT(
            shot=shot,
            run=run
        )

        self.page.set_solver(self.solver)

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

        layout.addWidget(
            QLabel("Time")
        )

        self.time_edit = QLineEdit("0.284")

        layout.addWidget(
            self.time_edit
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
        # Export
        # -------------------------------------------------

        export_button = QPushButton(
            "Export"
        )

        export_button.setObjectName(
            "exportButton"
        )

        layout.addWidget(
            export_button
        )

        return layout

    # =====================================================
    # SIDEBAR
    # =====================================================
    def create_sidebar(self):

        sidebar = QWidget()

        sidebar.setObjectName(
            "sidebar"
        )

        sidebar.setFixedWidth(
            220
        )

        layout = QVBoxLayout(
            sidebar
        )

        layout.setContentsMargins(
            16,
            16,
            16,
            16
        )

        layout.setSpacing(
            8
        )

        # -------------------------------------------------
        # AXIS title
        # -------------------------------------------------

        axis_title = QLabel(
            "AXIS"
        )

        axis_title.setObjectName(
            "sectionTitle"
        )

        layout.addWidget(
            axis_title
        )

        # -------------------------------------------------
        # Axis separator
        # -------------------------------------------------

        axis_line = QFrame()

        axis_line.setFrameShape(
            QFrame.Shape.HLine
        )

        axis_line.setFrameShadow(
            QFrame.Shadow.Plain
        )

        axis_line.setObjectName(
            "axisLine"
        )

        layout.addWidget(
            axis_line
        )

        # -------------------------------------------------
        # Axis values
        # -------------------------------------------------

        layout.addWidget(
            QLabel("R axis")
        )

        layout.addWidget(
            QLabel("Z axis")
        )

        layout.addWidget(
            QLabel("a minor")
        )

        # -------------------------------------------------
        # OPTIMIZATION title
        # -------------------------------------------------

        optimization_title = QLabel(
            "OPTIMIZATION"
        )

        optimization_title.setObjectName(
            "sectionTitle"
        )

        layout.addWidget(
            optimization_title
        )

        # -------------------------------------------------
        # Optimization separator
        # -------------------------------------------------

        optimization_line = QFrame()

        optimization_line.setFrameShape(
            QFrame.Shape.HLine
        )

        optimization_line.setFrameShadow(
            QFrame.Shadow.Plain
        )

        optimization_line.setObjectName(
            "axisLine"
        )

        layout.addWidget(
            optimization_line
        )

        layout.addStretch()

        return sidebar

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
                min-width: 170px;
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

        """)