"""「嵌入水印」页。"""

from __future__ import annotations

import os
import secrets
import string

import cv2
import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.config import (
    MAX_CIPHER_BYTES,
    MIN_REPEATS,
    STRENGTH_PROFILES,
    TOOL_VERSION,
    TOTAL_BITS,
    get_strength,
)
from ..core.encoder import (
    WatermarkError,
    WatermarkPayload,
    encode_framed,
    now_timestamp,
    validate_payload,
)
from ..core.crypto import derive_seed
from ..core.watermark_embed import embed
from ..io.image_io import (
    EXPORT_FORMATS,
    LoadedImage,
    load_image,
    save_image,
    suggest_export_path,
)
from ..utils.metrics import psnr, ssim
from ..utils.settings import AppSettings
from ..utils.worker import FunctionWorker
from .widgets import ImagePreview, KVEditor, StatusLabel, hline, muted, section_title


class EmbedPage(QWidget):
    def __init__(self, settings: AppSettings, dark: bool = False, parent=None):
        super().__init__(parent)
        self._settings = settings
        self._dark = dark
        self._loaded: LoadedImage | None = None
        self._watermarked: np.ndarray | None = None
        self._output_path: str = ""
        self._worker: FunctionWorker | None = None
        self.setAcceptDrops(True)
        self._build_ui()
        self._apply_settings()
        self._refresh_strength_hint()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        # ---- 左侧表单 ----
        form_card = QFrame()
        form_card.setObjectName("Card")
        form_layout = QVBoxLayout(form_card)
        form_layout.setContentsMargins(18, 14, 18, 14)
        form_layout.setSpacing(8)

        title = QLabel("嵌入水印")
        title.setObjectName("Title")
        form_layout.addWidget(title)
        form_layout.addWidget(muted("盲水印在人眼不可见的情况下写入时间、密钥标识与备注信息。支持把图片拖入窗口。"))

        # 图片
        form_layout.addWidget(section_title("图片"))
        file_row = QHBoxLayout()
        self.file_edit = QLineEdit()
        self.file_edit.setReadOnly(True)
        self.file_edit.setPlaceholderText("支持 PNG / BMP / JPG / JPEG / WebP")
        self.btn_pick = QPushButton("选择图片…")
        self.btn_pick.clicked.connect(self._select_image)
        file_row.addWidget(self.file_edit, 1)
        file_row.addWidget(self.btn_pick)
        form_layout.addLayout(file_row)
        self.image_info = muted("尚未选择图片")
        form_layout.addWidget(self.image_info)

        form_layout.addWidget(hline())

        # 水印信息
        info_head = QHBoxLayout()
        info_head.addWidget(section_title("水印信息"))
        info_head.addStretch(1)
        btn_clear = QPushButton("清空表单")
        btn_clear.setObjectName("Ghost")
        btn_clear.setFixedWidth(84)
        btn_clear.clicked.connect(self.clear_form)
        info_head.addWidget(btn_clear)
        form_layout.addLayout(info_head)
        form_layout.addWidget(self._label("时间日期"))
        time_row = QHBoxLayout()
        self.time_edit = QLineEdit(now_timestamp())
        self.time_edit.setPlaceholderText("YYYY-MM-DD HH:MM:SS")
        btn_now = QPushButton("当前时间")
        btn_now.setFixedWidth(88)
        btn_now.clicked.connect(lambda: self.time_edit.setText(now_timestamp()))
        time_row.addWidget(self.time_edit, 1)
        time_row.addWidget(btn_now)
        form_layout.addLayout(time_row)

        form_layout.addWidget(self._label("专属密钥（用于调制与加密，不会明文写入图片）"))
        key_row = QHBoxLayout()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("请输入口令或密钥（提取时必须一致）")
        self.chk_show_key = QCheckBox("显示")
        self.chk_show_key.toggled.connect(self._toggle_key_echo)
        btn_random = QPushButton("随机")
        btn_random.setFixedWidth(56)
        btn_random.setToolTip("用密码学安全随机源生成一个高强度密钥")
        btn_random.clicked.connect(self._random_key)
        key_row.addWidget(self.key_edit, 1)
        key_row.addWidget(self.chk_show_key)
        key_row.addWidget(btn_random)
        form_layout.addLayout(key_row)

        form_layout.addWidget(self._label("备注 / 水印文本"))
        self.note_edit = QPlainTextEdit()
        self.note_edit.setPlaceholderText("例如：© 2026 某某公司 内部资料，禁止外传")
        self.note_edit.setFixedHeight(58)
        form_layout.addWidget(self.note_edit)

        form_layout.addWidget(self._label("自定义字段（键名-值，可增删；与备注共享约 120 字节载荷空间，合计约容纳 20~40 个汉字或 100+ 个英文字符）"))
        self.kv_editor = KVEditor()
        form_layout.addWidget(self.kv_editor)

        form_layout.addWidget(hline())

        # 强度 / 导出
        form_layout.addWidget(section_title("嵌入参数"))
        form_layout.addWidget(self._label("强度档位"))
        self.strength_combo = QComboBox()
        for key, profile in STRENGTH_PROFILES.items():
            self.strength_combo.addItem(profile.label, key)
        self.strength_combo.currentIndexChanged.connect(self._refresh_strength_hint)
        form_layout.addWidget(self.strength_combo)
        self.strength_hint = muted("")
        form_layout.addWidget(self.strength_hint)
        self.capacity_hint = muted("")
        form_layout.addWidget(self.capacity_hint)

        form_layout.addWidget(self._label("导出路径"))
        out_row = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("选择导出位置")
        btn_out = QPushButton("浏览…")
        btn_out.setFixedWidth(70)
        btn_out.clicked.connect(self._browse_output)
        out_row.addWidget(self.out_edit, 1)
        out_row.addWidget(btn_out)
        form_layout.addLayout(out_row)

        fmt_row = QHBoxLayout()
        self.format_combo = QComboBox()
        self.format_combo.addItems(list(EXPORT_FORMATS))
        self.format_combo.currentTextChanged.connect(self._on_format_changed)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(70, 100)
        self.quality_spin.setSuffix(" %")
        self.quality_spin.setFixedWidth(90)
        self.quality_spin.setToolTip("JPEG 质量越高画质越好、对水印的破坏越小；质量低于 85 可能明显损伤水印")
        fmt_row.addWidget(QLabel("格式"))
        fmt_row.addWidget(self.format_combo)
        fmt_row.addStretch(1)
        fmt_row.addWidget(QLabel("JPEG 质量"))
        fmt_row.addWidget(self.quality_spin)
        form_layout.addLayout(fmt_row)

        # 操作按钮
        action_row = QHBoxLayout()
        self.btn_embed = QPushButton("生成并导出水印图片")
        self.btn_embed.setObjectName("Primary")
        self.btn_embed.clicked.connect(self._start_embed)
        self.btn_open = QPushButton("打开所在文件夹")
        self.btn_open.setEnabled(False)
        self.btn_open.clicked.connect(self._open_folder)
        action_row.addWidget(self.btn_embed, 1)
        action_row.addWidget(self.btn_open)
        form_layout.addLayout(action_row)

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._cancel)
        form_layout.addWidget(self.btn_cancel)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        form_layout.addWidget(self.progress)
        self.status = StatusLabel("待处理：选择图片并填写水印信息")
        form_layout.addWidget(self.status)
        form_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(form_card)
        scroll.setFixedWidth(452)
        root.addWidget(scroll)

        # ---- 右侧预览 / 结果 ----
        right = QVBoxLayout()
        right.setSpacing(12)

        preview_card = QFrame()
        preview_card.setObjectName("Card")
        pv = QVBoxLayout(preview_card)
        pv.setContentsMargins(14, 12, 14, 12)
        pv.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(section_title("预览"))
        head.addStretch(1)
        self.btn_view_origin = QPushButton("原图")
        self.btn_view_wm = QPushButton("水印图")
        self.btn_view_diff = QPushButton("差异 ×25")
        self.btn_view_diff.setToolTip("把嵌入前后差异放大约 25 倍显示，用于检查水印痕迹")
        for btn in (self.btn_view_origin, self.btn_view_wm, self.btn_view_diff):
            btn.setCheckable(True)
        self._view_group = QButtonGroup(self)
        self._view_group.setExclusive(True)
        self._view_group.addButton(self.btn_view_origin)
        self._view_group.addButton(self.btn_view_wm)
        self._view_group.addButton(self.btn_view_diff)
        self.btn_view_origin.setChecked(True)
        for btn in (self.btn_view_origin, self.btn_view_wm, self.btn_view_diff):
            btn.clicked.connect(self._refresh_preview)
        head.addWidget(self.btn_view_origin)
        head.addWidget(self.btn_view_wm)
        head.addWidget(self.btn_view_diff)
        pv.addLayout(head)

        self.preview = ImagePreview("选择图片后在此预览（也可直接拖入图片）", dark=self._dark)
        self.preview.setMinimumHeight(360)
        pv.addWidget(self.preview, 1)
        self.preview_caption = muted("")
        pv.addWidget(self.preview_caption)
        right.addWidget(preview_card, 1)

        result_card = QFrame()
        result_card.setObjectName("Card")
        rc = QGridLayout(result_card)
        rc.setContentsMargins(16, 14, 16, 14)
        rc.setHorizontalSpacing(24)
        rc.setVerticalSpacing(6)
        rc.addWidget(section_title("画质指标（嵌入前后对比）"), 0, 0, 1, 3)
        rc.addWidget(muted("PSNR（dB）"), 1, 0)
        rc.addWidget(muted("SSIM"), 1, 1)
        rc.addWidget(muted("水印重复次数"), 1, 2)
        self.psnr_label = QLabel("—")
        self.psnr_label.setObjectName("Metric")
        self.ssim_label = QLabel("—")
        self.ssim_label.setObjectName("Metric")
        self.repeat_label = QLabel("—")
        self.repeat_label.setObjectName("Metric")
        rc.addWidget(self.psnr_label, 2, 0)
        rc.addWidget(self.ssim_label, 2, 1)
        rc.addWidget(self.repeat_label, 2, 2)
        rc.setColumnStretch(3, 1)
        self.result_hint = muted("建议：PSNR ≥ 40 dB、SSIM ≥ 0.98 时肉眼基本无法分辨。")
        rc.addWidget(self.result_hint, 3, 0, 1, 4)
        right.addWidget(result_card)
        root.addLayout(right, 1)

    @staticmethod
    def _label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("Muted")
        return label

    # ------------------------------------------------------------ 拖放
    def dragEnterEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if urls:
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path:
                try:
                    self._set_loaded(load_image(path))
                except WatermarkError as exc:
                    QMessageBox.warning(self, "无法打开图片", str(exc))
                else:
                    break
        event.acceptProposedAction()

    # ------------------------------------------------------------ 设置/状态
    def _apply_settings(self) -> None:
        idx = self.format_combo.findText(self._settings.default_format)
        self.format_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.quality_spin.setValue(self._settings.jpeg_quality)
        strength = self._settings.default_strength
        pos = self.strength_combo.findData(strength)
        self.strength_combo.setCurrentIndex(pos if pos >= 0 else 0)
        self._sync_quality_enabled()

    def set_dark(self, dark: bool) -> None:
        self._dark = dark
        self.preview.set_dark(dark)

    def apply_settings(self) -> None:
        """设置页保存后，同步默认值（不影响已选图片）。"""
        self._apply_settings()

    def is_busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _toggle_key_echo(self, show: bool) -> None:
        self.key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if show else QLineEdit.EchoMode.Password
        )

    def _random_key(self) -> None:
        alphabet = string.ascii_letters + string.digits
        self.key_edit.setText("".join(secrets.choice(alphabet) for _ in range(24)))
        self.chk_show_key.setChecked(True)

    def _refresh_strength_hint(self) -> None:
        profile = get_strength(self.strength_combo.currentData())
        self.strength_hint.setText(
            f"{profile.description}（强度 T={profile.T:g}，档位越高越抗处理、画质损失相对更大）"
        )

    def _sync_quality_enabled(self) -> None:
        is_jpeg = self.format_combo.currentText().upper() in ("JPEG", "JPG")
        self.quality_spin.setEnabled(is_jpeg)

    def _on_format_changed(self) -> None:
        self._sync_quality_enabled()
        if self._loaded is not None and self.out_edit.text().strip():
            self.out_edit.setText(suggest_export_path(self._loaded.path, self.format_combo.currentText()))

    # ---------------------------------------------------------------- 图片
    def _select_image(self) -> None:
        start_dir = self._settings.last_export_dir
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择要嵌入水印的图片",
            start_dir,
            "图片文件 (*.png *.bmp *.jpg *.jpeg *.webp);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            loaded = load_image(path)
        except WatermarkError as exc:
            QMessageBox.warning(self, "无法打开图片", str(exc))
            return
        self._set_loaded(loaded)

    def _capacity_text(self, w: int, h: int) -> str:
        reps = (w // 8) * (h // 8) * 4 / TOTAL_BITS
        if reps < MIN_REPEATS:
            return (
                f"⚠ 图片过小（{w}×{h}）：每比特重复 {reps:.1f} 次，低于可靠下限 {MIN_REPEATS:g}，"
                "无法嵌入。建议 ≥ 640×480。"
            )
        return (
            f"可用槽位 {(w // 8) * (h // 8) * 4} 个 · 每比特重复 {reps:.1f} 次 · "
            f"载荷上限（压缩后）{MAX_CIPHER_BYTES} 字节"
        )

    def _set_loaded(self, loaded: LoadedImage) -> None:
        self._loaded = loaded
        self._watermarked = None
        self._output_path = ""
        self.btn_open.setEnabled(False)
        self.btn_view_origin.setChecked(True)

        self.file_edit.setText(loaded.path)
        size_kb = os.path.getsize(loaded.path) / 1024
        notes = "；".join(loaded.notes) if loaded.notes else "RGB 图像"
        self.image_info.setText(
            f"{loaded.width} × {loaded.height} 像素 · {size_kb:.0f} KB · {notes}"
        )

        self.capacity_hint.setText(self._capacity_text(loaded.width, loaded.height))
        reps = (loaded.width // 8) * (loaded.height // 8) * 4 / TOTAL_BITS
        self.btn_embed.setEnabled(reps >= MIN_REPEATS)
        if reps < MIN_REPEATS:
            self.status.set_state("error", "图片分辨率过低，无法嵌入水印")
        else:
            self.status.set_state("idle", "待处理：填写水印信息后点击「生成并导出水印图片」")
        self.out_edit.setText(suggest_export_path(loaded.path, self.format_combo.currentText()))
        self._refresh_preview()
        self.preview_caption.setText(f"{os.path.basename(loaded.path)} · {loaded.width}×{loaded.height}")

    def _refresh_preview(self) -> None:
        if self._loaded is None:
            self.preview.set_image(None)
            return
        if self.btn_view_diff.isChecked():
            if self._watermarked is not None:
                diff = cv2.absdiff(self._watermarked, self._loaded.bgr)
                self.preview.set_image(np.clip(diff.astype(np.float32) * 25.0, 0, 255).astype(np.uint8))
            else:
                self.preview.set_image(None)
        elif self.btn_view_wm.isChecked() and self._watermarked is not None:
            self.preview.set_image(self._watermarked)
        else:
            self.preview.set_image(self._loaded.bgr)

    def _browse_output(self) -> None:
        fmt = self.format_combo.currentText()
        ext = "jpg" if fmt.upper() == "JPEG" else "png"
        start = self.out_edit.text().strip() or suggest_export_path(
            self._loaded.path if self._loaded else "", fmt
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "选择导出位置", start, f"{fmt} 图片 (*.{ext})"
        )
        if path:
            if not path.lower().endswith((".png", ".jpg", ".jpeg")):
                path += "." + ext
            self.out_edit.setText(path)

    # ---------------------------------------------------------------- 嵌入
    def _start_embed(self) -> None:
        if self._loaded is None:
            QMessageBox.information(self, "提示", "请先选择一张图片（也可以直接把图片拖进窗口）。")
            return
        if self.is_busy():
            return
        key = self.key_edit.text().strip()
        if not key:
            QMessageBox.information(self, "提示", "请填写专属密钥，提取时需要使用同一密钥。")
            return
        out_path = self.out_edit.text().strip()
        if not out_path:
            out_path = suggest_export_path(self._loaded.path, self.format_combo.currentText())
            self.out_edit.setText(out_path)
        fmt = self.format_combo.currentText()
        quality = int(self.quality_spin.value())

        payload = WatermarkPayload(
            timestamp=self.time_edit.text().strip() or now_timestamp(),
            note=self.note_edit.toPlainText().strip(),
            extras=self.kv_editor.pairs(),
            tool_version=TOOL_VERSION,
        )
        strength = self.strength_combo.currentData()
        bgr = self._loaded.bgr
        alpha = self._loaded.alpha

        # 先做一次本地校验（字段合法性 + 载荷长度），避免无谓的后台计算
        try:
            validate_payload(payload)
            seed = derive_seed(key)
            encode_framed(payload, seed)
        except WatermarkError as exc:
            QMessageBox.warning(self, "水印信息无法写入", str(exc))
            return

        self._set_busy(True, "正在生成水印…")

        def job(progress):
            def sub(ratio, text):
                progress(0.10 + 0.60 * max(0.0, min(1.0, ratio)), text)

            wm, stats = embed(bgr, payload, key, strength, sub)
            progress(0.75, "计算 PSNR / SSIM…")
            p = psnr(bgr, wm)
            s = ssim(bgr, wm)
            progress(0.90, "写出文件…")
            saved = save_image(out_path, wm, alpha, fmt, quality)
            progress(1.0, "完成")
            return {"wm": wm, "psnr": p, "ssim": s, "path": saved, "stats": stats}

        self._worker = FunctionWorker(job, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.succeeded.connect(self._on_embed_done)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.start()

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
        self.status.set_state("idle", "正在取消…")

    def _on_progress(self, value: int, text: str) -> None:
        self.progress.setValue(value)
        self.status.set_state("idle", text)

    def _on_embed_done(self, result: dict) -> None:
        self._set_busy(False)
        self._worker = None
        self._watermarked = result["wm"]
        self._output_path = result["path"]
        self.btn_open.setEnabled(True)
        self.btn_view_wm.setChecked(True)
        self._refresh_preview()

        p = result["psnr"]
        s = result["ssim"]
        self.psnr_label.setText(f"{p:.2f} dB")
        self.ssim_label.setText(f"{s:.4f}")
        self.repeat_label.setText(f"{result['stats']['repeat_per_bit']:.1f} ×")

        good = p >= 40.0 and s >= 0.98
        if good:
            self.result_hint.setText("不可见性良好，肉眼基本无法分辨。")
            self.status.set_state("ok", f"已完成：{result['path']}")
        else:
            self.result_hint.setText(
                "当前画质指标略低于建议值（40 dB / 0.98），如需更隐蔽可改用「高不可见性」档。"
            )
            self.status.set_state("warn", f"已完成：{result['path']}（画质提示）")
        self._settings.save_last_export_dir(result["path"])

    def _on_cancelled(self) -> None:
        self._set_busy(False)
        self._worker = None
        self.status.set_state("warn", "已取消。")

    def _on_worker_failed(self, message: str) -> None:
        self._set_busy(False)
        self._worker = None
        short = message.splitlines()[0]
        self.status.set_state("error", f"处理失败：{short}")
        QMessageBox.critical(self, "处理失败", message)

    def _set_busy(self, busy: bool, text: str = "") -> None:
        self.btn_embed.setEnabled(not busy and self._loaded is not None)
        self.btn_pick.setEnabled(not busy)
        self.btn_cancel.setVisible(busy)
        self.progress.setVisible(busy)
        if busy:
            self.progress.setValue(0)
            self.status.set_state("idle", text)
            self.psnr_label.setText("—")
            self.ssim_label.setText("—")
            self.repeat_label.setText("—")

    def _open_folder(self) -> None:
        if not self._output_path:
            return
        folder = os.path.dirname(os.path.abspath(self._output_path))
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def clear_form(self) -> None:
        self.time_edit.setText(now_timestamp())
        self.key_edit.clear()
        self.note_edit.clear()
        self.kv_editor.clear()
        self.psnr_label.setText("—")
        self.ssim_label.setText("—")
        self.repeat_label.setText("—")
        self.result_hint.setText("建议：PSNR ≥ 40 dB、SSIM ≥ 0.98 时肉眼基本无法分辨。")
        self.status.set_state("idle", "已清空表单（图片保留）")
        self.btn_view_origin.setChecked(True)
        self._refresh_preview()
