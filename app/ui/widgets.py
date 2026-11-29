"""通用界面控件：图片预览、键值对编辑器、状态标签。"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap, QFont
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .style import palette


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class ImagePreview(QFrame):
    """按比例缩放显示的图片预览（棋盘底纹 + 占位提示）。"""

    def __init__(self, placeholder: str = "尚未选择图片", dark: bool = False, parent=None):
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._placeholder = placeholder
        self._dark = dark
        self.setMinimumHeight(240)
        self.setObjectName("Card")

    def set_dark(self, dark: bool) -> None:
        self._dark = dark
        self.update()

    def set_image(self, bgr: np.ndarray | None) -> None:
        self._pixmap = QPixmap.fromImage(bgr_to_qimage(bgr)) if bgr is not None else None
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(10, 10, -10, -10)
        colors = palette(self._dark)

        if self._pixmap is None:
            p.setPen(QColor(colors["muted"]))
            f = QFont(self.font())
            f.setPointSize(10)
            p.setFont(f)
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._placeholder)
            p.end()
            return

        # 棋盘格背景，便于观察透明区域
        p.save()
        p.setClipRect(rect)
        cell = 12
        base = QColor(colors["alt"])
        alt = QColor(colors["soft"])
        for y in range(rect.top(), rect.bottom() + 1, cell):
            for x in range(rect.left(), rect.right() + 1, cell):
                p.fillRect(QRectF(x, y, cell, cell), alt if ((x // cell + y // cell) % 2) else base)
        p.restore()

        scaled = self._pixmap.size().scaled(rect.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x = rect.left() + (rect.width() - scaled.width()) / 2
        y = rect.top() + (rect.height() - scaled.height()) / 2
        p.drawPixmap(QRectF(x, y, scaled.width(), scaled.height()), self._pixmap, QRectF(self._pixmap.rect()))
        p.end()


class StatusLabel(QLabel):
    """带状态颜色的提示文字。"""

    def __init__(self, text: str = "待处理", parent=None):
        super().__init__(text, parent)
        self.setWordWrap(True)
        self.set_state("idle", text)

    def set_state(self, state: str, text: str) -> None:
        name = {"ok": "StatusOk", "warn": "StatusWarn", "error": "StatusError"}.get(state, "StatusIdle")
        self.setObjectName(name)
        self.setText(text)
        # objectName 变化后需要重新应用样式
        self.style().unpolish(self)
        self.style().polish(self)


class KVEditor(QWidget):
    """自定义键值对编辑器：可增删的行。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: list[tuple[QLineEdit, QLineEdit, QWidget]] = []
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)

        self._rows_box = QVBoxLayout()
        self._rows_box.setContentsMargins(0, 0, 0, 0)
        self._rows_box.setSpacing(6)
        self._layout.addLayout(self._rows_box)

        add_btn = QPushButton("+ 添加字段")
        add_btn.setObjectName("Ghost")
        # clicked 信号会带一个 bool 参数，必须用 lambda 丢弃，
        # 否则 False 会传进 add_row(key=...) 导致 QLineEdit(bool) 类型错误
        add_btn.clicked.connect(lambda: self.add_row())
        self._layout.addWidget(add_btn, 0, Qt.AlignmentFlag.AlignLeft)

    def add_row(self, key: str = "", value: str = "") -> None:
        key = key if isinstance(key, str) else ""
        value = value if isinstance(value, str) else ""
        row = QWidget(self)
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        k = QLineEdit(key)
        k.setPlaceholderText("键名")
        v = QLineEdit(value)
        v.setPlaceholderText("值")
        del_btn = QPushButton("删除")
        del_btn.setFixedWidth(52)
        del_btn.clicked.connect(lambda: self._remove_row(row))
        h.addWidget(k, 2)
        h.addWidget(v, 3)
        h.addWidget(del_btn, 0)
        self._rows_box.addWidget(row)
        self._rows.append((k, v, row))

    def _remove_row(self, row: QWidget) -> None:
        self._rows = [r for r in self._rows if r[2] is not row]
        self._rows_box.removeWidget(row)
        row.setParent(None)
        row.deleteLater()

    def pairs(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for k, v, _ in self._rows:
            key = k.text().strip()
            if key:
                out[key] = v.text().strip()
        return out

    def clear(self) -> None:
        for _, _, row in list(self._rows):
            self._rows_box.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self._rows.clear()


def section_title(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("SectionTitle")
    return label


def hline() -> QFrame:
    line = QFrame()
    line.setObjectName("HLine")
    line.setFrameShape(QFrame.Shape.HLine)
    line.setFixedHeight(1)
    return line


def muted(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("Muted")
    label.setWordWrap(True)
    return label
