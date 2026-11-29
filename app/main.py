"""程序入口。

开发环境：python -m app.main（工程根目录下）
打包后  ：盲水印工具.exe
"""

from __future__ import annotations

import os
import sys
import traceback


def _bootstrap_path() -> None:
    """兼容「python app/main.py」与「python -m app.main」两种启动方式。"""
    if __package__ in (None, ""):
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    _bootstrap_path()
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication, QMessageBox

    from app.ui.main_window import MainWindow
    from app.ui.style import build_qss

    app = QApplication(sys.argv)
    app.setApplicationName("BlindWatermarkTool")
    app.setOrganizationName("BlindWatermarkTool")

    font = QFont("Microsoft YaHei UI", 9)
    app.setFont(font)

    def excepthook(exc_type, exc_value, exc_tb):
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        QMessageBox.critical(None, "程序异常", f"发生未处理的异常：\n\n{text[-1500:]}")
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = excepthook

    from app.utils.settings import AppSettings

    dark = AppSettings().dark_theme
    app.setStyleSheet(build_qss(dark))

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
