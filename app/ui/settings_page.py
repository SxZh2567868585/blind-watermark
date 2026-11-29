"""「设置 / 关于」页。"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.config import (
    DEFAULT_STRENGTH,
    STRENGTH_PROFILES,
    TOOL_NAME,
    TOOL_VERSION,
)
from ..io.image_io import EXPORT_FORMATS
from ..utils.settings import AppSettings
from .widgets import muted, section_title


class SettingsPage(QWidget):
    theme_changed = Signal(bool)
    settings_applied = Signal()

    def __init__(self, settings: AppSettings, dark: bool = False, parent=None):
        super().__init__(parent)
        self._settings = settings
        self._dark = dark
        self._build_ui()
        self._load_values()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        body = QHBoxLayout()
        body.setSpacing(14)

        # ---- 常规设置 ----
        card = QFrame()
        card.setObjectName("Card")
        lay = QGridLayout(card)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setHorizontalSpacing(16)
        lay.setVerticalSpacing(12)

        title = QLabel("常规设置")
        title.setObjectName("Title")
        lay.addWidget(title, 0, 0, 1, 2)
        lay.addWidget(muted("这些偏好在下次启动时依然生效；密钥不会被保存。"), 1, 0, 1, 2)

        lay.addWidget(section_title("默认导出格式"), 2, 0)
        self.format_combo = QComboBox()
        self.format_combo.addItems(list(EXPORT_FORMATS))
        lay.addWidget(self.format_combo, 2, 1)

        lay.addWidget(section_title("默认强度档位"), 3, 0)
        self.strength_combo = QComboBox()
        for key, profile in STRENGTH_PROFILES.items():
            self.strength_combo.addItem(profile.label, key)
        lay.addWidget(self.strength_combo, 3, 1)

        lay.addWidget(section_title("默认导出目录"), 4, 0)
        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit()
        self.dir_edit.setReadOnly(True)
        btn_dir = QPushButton("选择…")
        btn_dir.setFixedWidth(72)
        btn_dir.clicked.connect(self._pick_dir)
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(btn_dir)
        lay.addLayout(dir_row, 4, 1)

        lay.addWidget(section_title("JPEG 质量"), 5, 0)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(70, 100)
        self.quality_spin.setSuffix(" %")
        lay.addWidget(self.quality_spin, 5, 1)

        lay.addWidget(section_title("界面主题"), 6, 0)
        self.theme_combo = QComboBox()
        self.theme_combo.addItem("浅色", False)
        self.theme_combo.addItem("深色", True)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        lay.addWidget(self.theme_combo, 6, 1)

        btn_row = QHBoxLayout()
        btn_save = QPushButton("保存设置")
        btn_save.setObjectName("Primary")
        btn_save.clicked.connect(self._save)
        btn_reset = QPushButton("恢复默认设置")
        btn_reset.clicked.connect(self._reset)
        btn_row.addWidget(btn_save)
        btn_row.addWidget(btn_reset)
        btn_row.addStretch(1)
        lay.addLayout(btn_row, 7, 0, 1, 2)
        lay.setRowStretch(8, 1)
        lay.setColumnStretch(1, 1)
        body.addWidget(card, 1)

        # ---- 关于 ----
        about = QFrame()
        about.setObjectName("Card")
        al = QVBoxLayout(about)
        al.setContentsMargins(20, 18, 20, 18)
        al.setSpacing(10)
        at = QLabel("关于")
        at.setObjectName("Title")
        al.addWidget(at)
        al.addWidget(
            muted(
                f"{TOOL_NAME} v{TOOL_VERSION}　·　Windows 桌面版　·　所有处理均在本机完成，不联网、不上传。"
            )
        )

        info = QLabel()
        info.setWordWrap(True)
        info.setTextFormat(Qt.TextFormat.RichText)
        info.setText(
            "<p><b>算法说明</b><br>"
            "亮度通道（YCbCr-Y）+ 8×8 正交 DCT 分块（与 JPEG 网格一致），把水印比特流写入"
            "密钥调制的 4 组中低频系数对差值符号上；比特流 = 96 位同步图样 + RS(240,210) 纠错码，"
            "载荷为「魔数 + 内容确定性 nonce + ChaCha20 加密的 JSON」。<br>"
            "纠错能力：可纠正 15 个字节错误，或结合软判决可靠度擦除最多 30 个字节；"
            "提取端通过由粗到细的缩放系数扫描、8×8 相位搜索与同步图样循环移位相关来对抗缩放与裁剪。<br>"
            "密钥经 PBKDF2-HMAC-SHA256（6 万次迭代）派生，只参与调制与加密；"
            "图片中不保存密钥明文，只保存 8 位不可逆指纹用于展示。</p>"
            "<p><b>鲁棒性边界</b><br>"
            "可稳定应对 JPEG（质量 ≥ 70）、50%–200% 等比缩放（横纵向轻微不均匀亦可）、轻度裁剪、"
            "亮度/对比度微调与轻度加噪；严重裁剪、剧烈滤镜、截图后极低质量压缩、屏幕翻拍等强破坏"
            "超出可恢复范围。</p>"
            "<p><b>免责声明</b><br>"
            "本工具用于自有作品的版权标注与内部溯源。请勿用于伪造来源、侵犯他人权利或误导性用途；"
            "任何技术都无法对已经发生的盗用提供绝对防护，水印仅作为维权辅助证据。</p>"
        )
        al.addWidget(info, 1)
        body.addWidget(about, 1)

        root.addLayout(body, 1)

    # ------------------------------------------------------------ 设置逻辑
    def _load_values(self) -> None:
        fmt_idx = self.format_combo.findText(self._settings.default_format)
        self.format_combo.setCurrentIndex(fmt_idx if fmt_idx >= 0 else 0)
        pos = self.strength_combo.findData(self._settings.default_strength or DEFAULT_STRENGTH)
        self.strength_combo.setCurrentIndex(pos if pos >= 0 else 0)
        self.dir_edit.setText(self._settings.last_export_dir)
        self.quality_spin.setValue(self._settings.jpeg_quality)
        self.theme_combo.setCurrentIndex(1 if self._settings.dark_theme else 0)

    def _pick_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择默认导出目录", self.dir_edit.text())
        if folder:
            self.dir_edit.setText(folder)

    def _on_theme_changed(self) -> None:
        dark = bool(self.theme_combo.currentData())
        self._settings.set_dark_theme(dark)
        self.theme_changed.emit(dark)

    def _save(self) -> None:
        self._settings.set_default_format(self.format_combo.currentText())
        self._settings.set_default_strength(self.strength_combo.currentData())
        self._settings.set_jpeg_quality(int(self.quality_spin.value()))
        self._settings.set_last_export_dir(self.dir_edit.text())
        self.settings_applied.emit()
        QMessageBox.information(self, "已保存", "设置已保存，将在下次操作时生效。")

    def _reset(self) -> None:
        if QMessageBox.question(
            self, "恢复默认设置", "确定要清除所有偏好并恢复默认设置吗？"
        ) != QMessageBox.StandardButton.Yes:
            return
        self._settings.reset()
        self._load_values()
        self.theme_combo.setCurrentIndex(0)
        self._settings.set_dark_theme(False)
        self.theme_changed.emit(False)
        self.settings_applied.emit()
        QMessageBox.information(self, "已恢复", "已恢复默认设置。")
