"""Палитры, иконки и общие элементы интерфейса."""

from pathlib import Path

from PySide6.QtCore import QDir, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

ICONS = {
    "logo": "M12 2 22 7.5 12 13 2 7.5Z M2 12 12 17.5 22 12 M2 16.5 12 22 22 16.5",
    "cube": "M12 2 21 7 21 17 12 22 3 17 3 7Z M3 7 12 12 21 7 M12 12V22",
    "wire": "M12 2 21 7 21 17 12 22 3 17 3 7Z M3 7 12 12 21 7 M12 12V22 M12 2V12 M3 17 12 12 21 17",
    "train": "M4 19V12 M10 19V5 M16 19V9 M22 19V2 M2 21H23",
    "play": "M6 4 20 12 6 20Z",
    "stop": "M5 5H19V19H5Z",
    "folder": "M3 6Q3 4 5 4H9L12 7H20Q22 7 22 9V18Q22 20 20 20H5Q3 20 3 18Z M3 10H22",
    "import": "M12 2V15 M6.5 9.5 12 15 17.5 9.5 M3 15V20Q3 21 5 21H19Q21 21 21 20V15",
    "export": "M12 16V3 M6.5 8.5 12 3 17.5 8.5 M3 15V20Q3 21 5 21H19Q21 21 21 20V15",
    "photo": "M5 3H19Q21 3 21 5V19Q21 21 19 21H5Q3 21 3 19V5Q3 3 5 3Z M3 17 9 11 13 15 16 12 21 17 M14 7A1.5 1.5 0 1 1 17 7A1.5 1.5 0 1 1 14 7",
    "refresh": "M3 10A9 9 0 1 1 5 18 M3 4V10H9",
    "plus": "M4 12H20 M12 4V20",
    "minus": "M4 12H20",
    "close": "M5 5 19 19 M19 5 5 19",
    "fit": "M3 9V3H9 M15 3H21V9 M21 15V21H15 M9 21H3V15",
    "slider": "M3 6H9 M14 6H21 M3 17H13 M18 17H21 M9 3.5H14V8.5H9Z M13 14.5H18V19.5H13Z",
    "moon": "M20 15A9 9 0 0 1 9 4 9 9 0 1 0 20 15Z",
    "sun": "M12 7A5 5 0 1 1 12 17A5 5 0 1 1 12 7 M12 1V4 M12 20V23 M1 12H4 M20 12H23 M4 4 6 6 M18 18 20 20 M4 20 6 18 M18 6 20 4",
    "list": "M4 6H5 M9 6H21 M4 12H5 M9 12H21 M4 18H5 M9 18H21",
    "copy": "M8 8H21V21H8Z M16 5V3H3V16H5",
    "chart": "M3 3V21H21 M6 15 11 10 14 13 21 5",
    "arrow": "M5 12H19 M13 6 19 12 13 18",
    "spark": "M10 3 12 10 19 12 12 14 10 21 8 14 1 12 8 10Z M19 2V8 M16 5H22",
}


def icon(key, color="#8acbff", size=20):
    data = (
        f'<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">'
        f'<path d="{ICONS[key]}" stroke="{color}" stroke-width="1.85" '
        'fill="none" stroke-linejoin="round" stroke-linecap="round"/></svg>'
    )
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    QSvgRenderer(data.encode()).render(painter)
    painter.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def label(text="", role=""):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(role)
    return w


def button(text, key=None, role="", tip=""):
    b = QPushButton(text)
    b.setObjectName(role)
    b.setProperty("symbol", key)
    b.setCursor(Qt.PointingHandCursor)
    if tip:
        b.setToolTip(tip)
        b.setAccessibleName(tip)
    if not text:
        b.setFixedSize(34, 34)
    b.setIconSize(QSize(17, 17))
    return b


def row(*children, gap=10):
    h = QHBoxLayout()
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(gap)
    for w in children:
        if w is None:
            h.addStretch()
        elif isinstance(w, int):
            h.addSpacing(w)
        else:
            h.addWidget(w)
    return h


def panel(role="card", margin=18, gap=12):
    w = QFrame()
    w.setObjectName(role)
    lay = QVBoxLayout(w)
    lay.setContentsMargins(margin, margin, margin, margin)
    lay.setSpacing(gap)
    return w, lay


def palette(dark):
    if dark:
        return dict(
            bg="#10151e",
            pane="#181f2b",
            field="#101722",
            line="#2b3748",
            ink="#ecf1f8",
            mid="#a7b6ca",
            quiet="#8194ac",
            accent="#58dfc4",
            hover="#243346",
            tint="#163c3e",
            primary="#60e4ca",
            hot="#87f2dc",
            risk="#ff9b8c",
            sel="#24465d",
            deep="#0d131d",
        )
    return dict(
        bg="#eff3f7",
        pane="#ffffff",
        field="#f6f8fb",
        line="#d8e0e8",
        ink="#14243a",
        mid="#495e75",
        quiet="#61758b",
        accent="#007863",
        hover="#e7eef6",
        tint="#d8f6ee",
        primary="#58dec1",
        hot="#72eacf",
        risk="#b53e39",
        sel="#d7ebff",
        deep="#eef3f9",
    )


def restyle(root, dark):
    colors = palette(dark)
    for b in root.findChildren(QPushButton):
        key = b.property("symbol")
        if key:
            col = "#0a362f" if b.objectName() == "primary" else colors["mid"]
            if b.objectName() == "nav" and b.isChecked():
                col = colors["accent"]
            if b.objectName() == "danger":
                col = colors["risk"]
            b.setIcon(icon(key, col))


def apply_theme(app, dark):
    QDir.setSearchPaths("studioicons", [str(Path(__file__).resolve().parent)])
    c = palette(dark)
    pal = QPalette()
    for role, key in [
        (QPalette.Window, "bg"),
        (QPalette.Base, "field"),
        (QPalette.Button, "pane"),
        (QPalette.Text, "ink"),
        (QPalette.ButtonText, "ink"),
        (QPalette.WindowText, "ink"),
        (QPalette.Highlight, "sel"),
        (QPalette.HighlightedText, "ink"),
        (QPalette.PlaceholderText, "quiet"),
        (QPalette.ToolTipBase, "pane"),
        (QPalette.ToolTipText, "ink"),
    ]:
        pal.setColor(role, QColor(c[key]))
    app.setPalette(pal)
    app.setStyleSheet(
        """
    QWidget {color:%(ink)s; font-size:13px;}
    QMainWindow,QDialog,QMessageBox {background:%(bg)s;}
    QFrame#card,QFrame#controls {background:%(pane)s; border:1px solid %(line)s; border-radius:13px;}
    QFrame#bar {background:%(pane)s; border-bottom:1px solid %(line)s;}
    QFrame#status {background:%(pane)s; border-top:1px solid %(line)s;}
    QLabel#brand {font-size:19px; font-weight:750;}
    QLabel#title {font-size:25px; font-weight:700;}
    QLabel#heading {font-size:16px; font-weight:650;}
    QLabel#sub {font-size:13px; color:%(mid)s; font-weight:500;}
    QLabel#small {font-size:12px; color:%(quiet)s;}
    QLabel#accent {font-weight:650; color:%(accent)s;}
    QLabel#tag {border-radius:6px; padding:5px 9px; background:%(tint)s; color:%(accent)s; font-size:12px; font-weight:650;}
    QLabel#warning {color:%(risk)s; font-size:12px;}
    QLabel#photo {background:%(field)s; border:1px dashed %(quiet)s; border-radius:8px; color:%(mid)s;}
    QPushButton,QToolButton {background:%(field)s; border:1px solid %(line)s; border-radius:8px;
        min-height:18px; padding:8px 12px; font-size:13px; font-weight:600;}
    QPushButton[text=""] {padding:0;}
    QPushButton#flat,QPushButton#nav {background:transparent; border:1px solid transparent;}
    QPushButton#nav {color:%(mid)s; padding:9px 13px;}
    QPushButton:hover,QToolButton:hover {background:%(hover)s;}
    QPushButton#flat:hover,QPushButton#nav:hover {background:%(hover)s;}
    QPushButton:checked,QPushButton#nav:checked {color:%(accent)s; background:%(tint)s;}
    QPushButton#primary {color:#092f2c; background:%(primary)s; border:0; padding:11px 18px;}
    QPushButton#primary:hover {background:%(hot)s;}
    QPushButton#danger {color:%(risk)s;}
    QPushButton:disabled,QPushButton#primary:disabled,QPushButton#flat:disabled {background:%(line)s; color:%(quiet)s;}
    QPushButton#menu {background:transparent; border:1px solid transparent; padding-right:21px;}
    QPushButton#menu:hover {background:%(hover)s;}
    QPushButton::menu-indicator {image:url(studioicons:down.svg); width:14px; height:14px; subcontrol-position:center right;}
    QMenu {background:%(pane)s; border:1px solid %(line)s; border-radius:7px; padding:6px;}
    QMenu::item {padding:9px 17px; border-radius:4px;}
    QMenu::item:selected {background:%(hover)s;}
    QMenu::item:disabled {color:%(quiet)s;}
    QMenu::separator {height:1px; background:%(line)s; margin:5px;}
    QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit,QTextEdit,QListWidget {
        background:%(field)s; border:1px solid %(line)s; border-radius:7px; padding:7px 9px; min-height:18px;}
    QLineEdit:focus,QComboBox:focus,QPlainTextEdit:focus {border-color:%(accent)s;}
    QComboBox {padding-right:22px;}
    QComboBox::drop-down {border:0px; width:26px;}
    QComboBox::down-arrow {image:url(studioicons:down.svg); width:15px; height:15px;}
    QComboBox QAbstractItemView {background:%(pane)s; padding:6px; selection-background-color:%(hover)s;}
    QPlainTextEdit#log {padding:8px; background:%(deep)s; font-family:"Cascadia Mono","DejaVu Sans Mono","Consolas"; font-size:12px; color:%(mid)s;}
    QTableWidget {background:transparent; border:0; gridline-color:%(line)s; outline:0;}
    QTableWidget::item {padding:2px 6px; border:0px; border-bottom:1px solid %(line)s;}
    QHeaderView {background:transparent; border:0;}
    QHeaderView::section {padding:8px 6px; font-size:12px; font-weight:500; border:none; background:%(field)s; color:%(mid)s;}
    QProgressBar {border:0; height:5px; background:%(line)s; border-radius:2px;}
    QProgressBar::chunk {background:%(accent)s; border-radius:2px;}
    QScrollArea {border:none; background:transparent;}
    QScrollBar:vertical {background:transparent; width:9px;}
    QScrollBar::handle:vertical {background:%(line)s; border-radius:4px; min-height:26px;}
    QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
    QTabWidget::pane {border:1px solid %(line)s; background:%(pane)s;}
    QTabBar::tab {padding:10px 16px; background:%(field)s; color:%(mid)s;}
    QTabBar::tab:selected {background:%(tint)s; color:%(accent)s;}
    QCheckBox {spacing:7px;}
    QToolTip {padding:6px; color:%(ink)s; background:%(pane)s; border:1px solid %(line)s;}
    """
        % c
    )
