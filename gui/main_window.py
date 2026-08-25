from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
)

from gui.pages.equilibrium_page import EquilibriumPage


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("T-FIT")
        self.resize(1400, 900)

        self.build_ui()

    def build_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        # Title
        title = QLabel("TT-1 EQUILIBRIUM ANALYSIS")
        main_layout.addWidget(title)

        # Mode selection
        mode_layout = QHBoxLayout()

        single_step_button = QPushButton("SINGLE TIME STEP")
        time_series_button = QPushButton("TIME SERIES")

        mode_layout.addWidget(single_step_button)
        mode_layout.addWidget(time_series_button)

        main_layout.addLayout(mode_layout)

        # Top toolbar
        main_layout.addLayout(self.create_toolbar())

        # Main content
        content_layout = QHBoxLayout()

        content_layout.addWidget(self.create_sidebar())

        self.page = EquilibriumPage()
        content_layout.addWidget(self.page, stretch=1)

        main_layout.addLayout(content_layout)

    def create_toolbar(self):

        layout = QHBoxLayout()

        layout.addWidget(QLabel("Shot"))
        layout.addWidget(QLineEdit("4398"))

        layout.addWidget(QLabel("Run"))
        layout.addWidget(QLineEdit("1003"))

        layout.addWidget(QLabel("Time"))
        layout.addWidget(QLineEdit("0.284"))

        layout.addStretch()

        layout.addWidget(QPushButton("Load"))
        layout.addWidget(QPushButton("Export Figures"))

        return layout

    def create_sidebar(self):

        sidebar = QWidget()
        sidebar.setFixedWidth(220)

        layout = QVBoxLayout(sidebar)

        layout.addWidget(QLabel("DISPLAY"))
        layout.addStretch()

        return sidebar