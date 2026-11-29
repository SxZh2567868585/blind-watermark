"""「提取水印」页。"""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.encoder import WatermarkError
from ..core.watermark_extract import ExtractResult, extract
from ..io.image_io import load_image
from ..utils.settings import AppSettings
from ..utils.worker import CancelledError, FunctionWorker
from .style import palette
from .widgets import StatusLabel, hline, muted, section_title

STATUS_TEXT = {"ok": "通过", "failed": "校验失败", "not_found": "未检测到水印"}


class ExtractPage(QWidget):
    def __init__(self, settings: AppSettings, dark: bool = False, parent=None):
        super().__init__(parent)
        self._settings = settings
        self._dark = dark
        self._files: list[str] = []
        self._results: list[tuple[str, ExtractResult]] = []
        self._worker: FunctionWorker | None = None
        self.setAcceptDrops(True)
        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        # ---- 左侧 ----
        card = QFrame()
        card.setObjectName("Card")
        card.setFixedWidth(430)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        title = QLabel("提取水印")
        title.setObjectName("Title")
        lay.addWidget(title)
        lay.addWidget(muted("导入本工具生成的带水印图片，使用嵌入时的密钥进行校验与解析。支持拖入多张图片。"))

        lay.addWidget(section_title("待检测图片（可批量）"))
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.file_list.setMinimumHeight(150)
        lay.addWidget(self.file_list, 1)

        btn_row = QHBoxLayout()
        self.btn_add = QPushButton("添加图片…")
        self.btn_add.clicked.connect(self._add_files)
        btn_remove = QPushButton("移除选中")
        btn_remove.clicked.connect(self._remove_selected)
        btn_clear = QPushButton("清空列表")
        btn_clear.clicked.connect(self._clear_files)
        btn_row.addWidget(self.btn_add)
        btn_row.addWidget(btn_remove)
        btn_row.addWidget(btn_clear)
        lay.addLayout(btn_row)

        lay.addWidget(hline())
        lay.addWidget(section_title("密钥校验"))
        key_row = QHBoxLayout()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("请输入嵌入时使用的密钥")
        self.chk_show_key = QCheckBox("显示")
        self.chk_show_key.toggled.connect(
            lambda show: self.key_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if show else QLineEdit.EchoMode.Password
            )
        )
        key_row.addWidget(self.key_edit, 1)
        key_row.addWidget(self.chk_show_key)
        lay.addLayout(key_row)
        lay.addWidget(muted("密钥错误时不会解出任何明文，并会提示校验失败。"))

        self.btn_extract = QPushButton("开始提取")
        self.btn_extract.setObjectName("Primary")
        self.btn_extract.clicked.connect(self._start_extract)
        lay.addWidget(self.btn_extract)

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._cancel)
        lay.addWidget(self.btn_cancel)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        lay.addWidget(self.progress)
        self.status = StatusLabel("待处理：添加图片并输入密钥")
        lay.addWidget(self.status)
        lay.addStretch(0)
        root.addWidget(card)

        # ---- 右侧 ----
        right = QVBoxLayout()
        right.setSpacing(12)

        table_card = QFrame()
        table_card.setObjectName("Card")
        tc = QVBoxLayout(table_card)
        tc.setContentsMargins(14, 12, 14, 12)
        tc.setSpacing(8)
        tc.addWidget(section_title("提取结果"))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["文件", "状态", "置信度", "摘要"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1, 110)
        self.table.setColumnWidth(2, 80)
        self.table.itemSelectionChanged.connect(self._show_details)
        tc.addWidget(self.table, 1)
        right.addWidget(table_card, 3)

        detail_card = QFrame()
        detail_card.setObjectName("Card")
        dc = QVBoxLayout(detail_card)
        dc.setContentsMargins(14, 12, 14, 12)
        dc.setSpacing(8)
        dc.addWidget(section_title("水印详情"))
        self.detail_table = QTableWidget(0, 2)
        self.detail_table.setHorizontalHeaderLabels(["字段", "内容"])
        self.detail_table.verticalHeader().setVisible(False)
        self.detail_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.detail_table.setAlternatingRowColors(True)
        self.detail_table.setWordWrap(True)
        dh = self.detail_table.horizontalHeader()
        dh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        dh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.detail_table.setColumnWidth(0, 120)
        dc.addWidget(self.detail_table, 1)
        right.addWidget(detail_card, 2)

        root.addLayout(right, 1)

    def set_dark(self, dark: bool) -> None:
        self._dark = dark
        self._refresh_status_colors()

    # ------------------------------------------------------------ 拖放
    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.toLocalFile()]
        self._add_paths(paths)
        event.acceptProposedAction()

    # ---------------------------------------------------------------- 文件
    def _add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择待检测图片",
            self._settings.last_export_dir,
            "图片文件 (*.png *.bmp *.jpg *.jpeg *.webp);;所有文件 (*.*)",
        )
        self._add_paths(paths)

    def _add_paths(self, paths: list[str]) -> None:
        added = 0
        for path in paths:
            if path and path not in self._files:
                self._files.append(path)
                self.file_list.addItem(os.path.basename(path) + f"    （{path}）")
                added += 1
        if added:
            self.status.set_state("idle", f"已添加 {added} 张图片，输入密钥后开始提取")

    def _remove_selected(self) -> None:
        rows = sorted({self.file_list.row(item) for item in self.file_list.selectedItems()}, reverse=True)
        for row in rows:
            self.file_list.takeItem(row)
            if 0 <= row < len(self._files):
                self._files.pop(row)

    def _clear_files(self) -> None:
        self._files.clear()
        self.file_list.clear()
        self._results.clear()
        self.table.setRowCount(0)
        self.detail_table.setRowCount(0)
        self.status.set_state("idle", "已清空列表")

    # ---------------------------------------------------------------- 提取
    def _start_extract(self) -> None:
        if not self._files:
            QMessageBox.information(self, "提示", "请先添加待检测的图片（也可以直接拖入窗口）。")
            return
        if self.is_busy():
            return
        key = self.key_edit.text().strip()
        if not key:
            QMessageBox.information(self, "提示", "请输入嵌入时使用的密钥。")
            return

        self._set_busy(True)
        files = list(self._files)

        def job(progress):
            results = []
            total = len(files)
            cancelled = False
            for index, path in enumerate(files):
                def sub(ratio: float, text: str, _i=index, _p=path):
                    overall = (_i + max(0.0, min(1.0, ratio))) / total
                    progress(overall, f"{os.path.basename(_p)}：{text}")

                try:
                    loaded = load_image(path)
                    res = extract(loaded.bgr, key, sub)
                except CancelledError:
                    cancelled = True
                    break
                except WatermarkError as exc:
                    res = ExtractResult(status="failed", message=str(exc))
                except Exception as exc:  # 单张失败不影响其它图片
                    res = ExtractResult(status="failed", message=f"处理异常：{exc}")
                results.append((path, res))
                progress((index + 1) / total, f"已完成 {index + 1}/{total}")
            return {"results": results, "cancelled": cancelled, "total": total}

        self._worker = FunctionWorker(job, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.succeeded.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.start()

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
        self.status.set_state("idle", "正在取消…")

    def _on_progress(self, value: int, text: str) -> None:
        self.progress.setValue(value)
        self.status.set_state("idle", text)

    def _on_done(self, payload: dict) -> None:
        self._set_busy(False)
        self._worker = None
        results = payload["results"]
        self._results = results
        self._fill_table()
        ok_count = sum(1 for _, r in results if r.ok)
        if payload.get("cancelled"):
            self.status.set_state(
                "warn", f"已取消：已处理 {len(results)}/{payload['total']} 张（校验通过 {ok_count} 张）"
            )
        elif ok_count == len(results):
            self.status.set_state("ok", f"全部完成：{ok_count}/{len(results)} 张校验通过")
        elif ok_count:
            self.status.set_state("warn", f"完成：{ok_count}/{len(results)} 张校验通过")
        else:
            self.status.set_state("error", f"完成：{len(results)} 张均未通过校验")

    def _on_cancelled(self) -> None:
        self._set_busy(False)
        self._worker = None
        self.status.set_state("warn", "已取消。")

    def _on_failed(self, message: str) -> None:
        self._set_busy(False)
        self._worker = None
        self.status.set_state("error", f"提取失败：{message.splitlines()[0]}")
        QMessageBox.critical(self, "提取失败", message)

    def _set_busy(self, busy: bool) -> None:
        self.btn_extract.setEnabled(not busy)
        self.btn_add.setEnabled(not busy)
        self.btn_cancel.setVisible(busy)
        self.progress.setVisible(busy)
        if busy:
            self.progress.setValue(0)
            self.status.set_state("idle", "正在解析…")

    def is_busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    # ---------------------------------------------------------------- 展示
    def _fill_table(self) -> None:
        self.table.setRowCount(len(self._results))
        colors = palette(self._dark)
        for row, (path, res) in enumerate(self._results):
            name_item = QTableWidgetItem(os.path.basename(path))
            name_item.setToolTip(path)
            status_item = QTableWidgetItem(STATUS_TEXT.get(res.status, res.status))
            status_item.setForeground(QBrush(QColor(colors["success"] if res.ok else colors["danger"])))
            conf_item = QTableWidgetItem(f"{res.confidence * 100:.0f}%" if res.ok else "—")
            conf_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            summary = ""
            if res.ok and res.payload:
                ts = res.payload.get("timestamp", "")
                note = res.payload.get("note", "")
                summary = f"{ts}　{note[:24]}" if note else ts
            else:
                summary = res.message.split("。")[0]
            summary_item = QTableWidgetItem(summary)
            summary_item.setToolTip(summary)
            self.table.setItem(row, 0, name_item)
            self.table.setItem(row, 1, status_item)
            self.table.setItem(row, 2, conf_item)
            self.table.setItem(row, 3, summary_item)
        if self._results:
            self.table.selectRow(0)
            self._show_details()

    def _refresh_status_colors(self) -> None:
        if self._results:
            self._fill_table()

    def _show_details(self) -> None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return
        index = rows[0].row()
        if index >= len(self._results):
            return
        path, res = self._results[index]
        data: list[tuple[str, str]] = [("文件", path)]
        data.append(("校验状态", STATUS_TEXT.get(res.status, res.status)))
        if res.ok and res.payload:
            payload = res.payload
            data.append(("时间日期", str(payload.get("timestamp", ""))))
            data.append(("密钥标识", f"{payload.get('key_id', '')}（指纹，非完整密钥）"))
            data.append(("备注", str(payload.get("note", "")) or "（空）"))
            extras = payload.get("extras") or {}
            if extras:
                for k, v in extras.items():
                    data.append((f"自定义 · {k}", str(v)))
            else:
                data.append(("自定义字段", "（无）"))
            data.append(("工具版本", str(payload.get("tool_version", ""))))
            data.append(("置信度", f"{res.confidence * 100:.1f}%"))
            details = res.details or {}
            data.append(
                (
                    "同步信息",
                    f"同步得分 {details.get('sync_score', 0)} · 缩放还原 {details.get('scale_undo')} · 相位 {details.get('phase')}",
                )
            )
            data.append(("提示", res.message))
        else:
            data.append(("原因", res.message))
            if res.details:
                data.append(("检测信息", f"最高同步得分 {res.details.get('sync_score', 0)}"))
        self.detail_table.setRowCount(len(data))
        for row, (k, v) in enumerate(data):
            key_item = QTableWidgetItem(k)
            val_item = QTableWidgetItem(v)
            val_item.setToolTip(v)
            self.detail_table.setItem(row, 0, key_item)
            self.detail_table.setItem(row, 1, val_item)
