"""资源路径：兼容「源码运行」与「PyInstaller 单文件（sys._MEIPASS）」两种环境。"""

from __future__ import annotations

import os
import sys


def project_root() -> str:
    """工程根目录（含 assets/）。打包后为解包临时目录。"""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def resource_path(*parts: str) -> str:
    return os.path.join(project_root(), *parts)
