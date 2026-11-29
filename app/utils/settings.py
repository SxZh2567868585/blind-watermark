"""应用设置持久化（QSettings，INI 格式，写入用户配置目录）。"""

from __future__ import annotations

import os

from PySide6.QtCore import QSettings, QStandardPaths

from ..core.config import DEFAULT_STRENGTH


class AppSettings:
    """记住最近导出目录、默认格式、默认强度等偏好。

    出于安全考虑，不保存用户输入的密钥。
    """

    def __init__(self) -> None:
        self._s = QSettings(
            QSettings.Format.IniFormat,
            QSettings.Scope.UserScope,
            "BlindWatermarkTool",
            "BlindWatermarkTool",
        )

    # --- 读取 ---
    @property
    def last_export_dir(self) -> str:
        default_dir = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
        return self._s.value("export/dir", default_dir, type=str)

    @property
    def default_format(self) -> str:
        return self._s.value("export/format", "PNG", type=str)

    @property
    def jpeg_quality(self) -> int:
        return int(self._s.value("export/jpeg_quality", 95, type=int))

    @property
    def default_strength(self) -> str:
        return self._s.value("embed/strength", DEFAULT_STRENGTH, type=str)

    @property
    def dark_theme(self) -> bool:
        return self._s.value("ui/dark", False, type=bool)

    # --- 写入 ---
    def save_last_export_dir(self, path: str) -> None:
        if path:
            self._s.setValue("export/dir", os.path.dirname(os.path.abspath(path)))

    def set_last_export_dir(self, directory: str) -> None:
        """设置页直接指定导出目录。"""
        directory = (directory or "").strip()
        if directory:
            self._s.setValue("export/dir", os.path.abspath(directory))

    def set_default_format(self, fmt: str) -> None:
        self._s.setValue("export/format", fmt)

    def set_jpeg_quality(self, quality: int) -> None:
        self._s.setValue("export/jpeg_quality", int(quality))

    def set_default_strength(self, strength: str) -> None:
        self._s.setValue("embed/strength", strength)

    def set_dark_theme(self, dark: bool) -> None:
        self._s.setValue("ui/dark", bool(dark))

    def reset(self) -> None:
        self._s.clear()
        self._s.sync()
