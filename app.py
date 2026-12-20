"""Запуск приложения PartUNet Studio."""

import os
import sys
from pathlib import Path
from PySide6.QtWidgets import QApplication
from ui.window import Window


def main():
    os.chdir(Path(__file__).resolve().parent)
    app = QApplication(sys.argv)
    app.setOrganizationName("PartUNet")
    app.setApplicationName("PartUNet Studio")
    app.setStyle("Fusion")
    window = Window()
    screen = app.primaryScreen().availableGeometry()
    if screen.width() < 1280 or screen.height() < 850:
        window.showMaximized()
    else:
        window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
