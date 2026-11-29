"""主窗口：单窗口 + 三个标签页。"""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.config import TOOL_NAME, TOOL_VERSION
from ..utils.paths import resource_path
from ..utils.settings import AppSettings
from .embed_page import EmbedPage
from .extract_page import ExtractPage
from .settings_page import SettingsPage
from .style import build_qss
from .widgets import muted


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self._settings = AppSettings()
        self._dark = self._settings.dark_theme

        self.setWindowTitle(f"{TOOL_NAME} v{TOOL_VERSION}")
        self.resize(1280, 840)
        self.setMinimumSize(1120, 720)
        icon_path = resource_path("assets", "app.ico")
        if os.path.isfile(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)

        layout.addWidget(self._build_header())

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.embed_page = EmbedPage(self._settings, self._dark)
        self.extract_page = ExtractPage(self._settings, self._dark)
        self.settings_page = SettingsPage(self._settings, self._dark)
        self.tabs.addTab(self.embed_page, "嵌入水印")
        self.tabs.addTab(self.extract_page, "提取水印")
        self.tabs.addTab(self.settings_page, "设置 / 关于")
        layout.addWidget(self.tabs, 1)

        self.setCentralWidget(central)

        self.settings_page.theme_changed.connect(self._apply_theme)
        self.settings_page.settings_applied.connect(self.embed_page.apply_settings)

        self._apply_theme(self._dark)

    def _build_header(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("Card")
        row = QHBoxLayout(frame)
        row.setContentsMargins(18, 12, 18, 12)
        row.setSpacing(12)

        titles = QVBoxLayout()
        titles.setSpacing(2)
        name = QLabel(TOOL_NAME)
        name.setObjectName("Title")
        sub = muted("图片盲水印 · 时间/密钥/备注写入与校验 · 全流程本机离线处理")
        titles.addWidget(name)
        titles.addWidget(sub)
        row.addLayout(titles)
        row.addStretch(1)

        badge = QLabel(f"v{TOOL_VERSION}")
        badge.setObjectName("Hint")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedWidth(64)
        row.addWidget(badge)
        return frame

    def _apply_theme(self, dark: bool) -> None:
        self._dark = dark
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_qss(dark))
        self.embed_page.set_dark(dark)
        self.extract_page.set_dark(dark)

    def closeEvent(self, event) -> None:  # noqa: N802
        """有后台任务时先询问；确认退出则请求取消并短暂等待，避免线程残留。"""
        busy = [p for p in (self.embed_page, self.extract_page) if p.is_busy()]
        if not busy:
            event.accept()
            return
        answer = QMessageBox.question(
            self,
            "任务进行中",
            "嵌入/提取任务正在后台运行，确定要退出吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        for page in busy:
            if page._worker is not None:
                page._worker.request_cancel()
                page._worker.wait(1500)
        event.accept()
