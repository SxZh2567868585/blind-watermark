"""界面主题（浅色 / 深色）。

所有颜色集中在两个字典里，QSS 由模板生成，方便后续替换配色。
"""

from __future__ import annotations

LIGHT = {
    "bg": "#F4F6FB",
    "card": "#FFFFFF",
    "border": "#E3E8F0",
    "text": "#1B2430",
    "muted": "#6B7A90",
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "accent_text": "#FFFFFF",
    "soft": "#EEF3FF",
    "success": "#15803D",
    "warning": "#B45309",
    "danger": "#B91C1C",
    "input_bg": "#FBFCFE",
    "alt": "#F7F9FC",
}

DARK = {
    "bg": "#0E1525",
    "card": "#172033",
    "border": "#2A3750",
    "text": "#E6ECF5",
    "muted": "#94A3B8",
    "accent": "#3B82F6",
    "accent_hover": "#60A5FA",
    "accent_text": "#0B1220",
    "soft": "#1C2A44",
    "success": "#4ADE80",
    "warning": "#FBBF24",
    "danger": "#F87171",
    "input_bg": "#111A2C",
    "alt": "#141E33",
}

_QSS_TEMPLATE = """
QWidget {{
    color: {text};
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI";
    font-size: 13px;
}}
QMainWindow, QDialog {{
    background: {bg};
}}
QFrame#Card {{
    background: {card};
    border: 1px solid {border};
    border-radius: 12px;
}}
QFrame#HLine {{
    background: {border};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}
QLabel#Title {{
    font-size: 20px;
    font-weight: 600;
}}
QLabel#SectionTitle {{
    font-size: 13px;
    font-weight: 600;
    color: {text};
}}
QLabel#Muted {{
    color: {muted};
    font-size: 12px;
}}
QLabel#Hint {{
    color: {muted};
    font-size: 12px;
    background: {soft};
    border-radius: 6px;
    padding: 6px 8px;
}}
QLabel#StatusOk {{
    color: {success};
    font-weight: 600;
}}
QLabel#StatusWarn {{
    color: {warning};
    font-weight: 600;
}}
QLabel#StatusError {{
    color: {danger};
    font-weight: 600;
}}
QLabel#StatusIdle {{
    color: {muted};
}}
QLabel#Metric {{
    font-family: "Consolas", "Cascadia Mono", "Microsoft YaHei UI";
    font-size: 15px;
    font-weight: 600;
}}
QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox {{
    background: {input_bg};
    border: 1px solid {border};
    border-radius: 8px;
    padding: 6px 8px;
    selection-background-color: {accent};
    selection-color: {accent_text};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus {{
    border: 1px solid {accent};
}}
QLineEdit:disabled, QPlainTextEdit:disabled, QComboBox:disabled, QSpinBox:disabled {{
    color: {muted};
    background: {alt};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background: {card};
    border: 1px solid {border};
    selection-background-color: {soft};
    selection-color: {text};
    outline: none;
}}
QPushButton {{
    background: {card};
    border: 1px solid {border};
    border-radius: 8px;
    padding: 7px 14px;
    min-height: 18px;
}}
QPushButton:hover {{
    border-color: {accent};
    color: {accent};
}}
QPushButton:pressed {{
    background: {soft};
}}
QPushButton:disabled {{
    color: {muted};
    border-color: {border};
    background: {alt};
}}
QPushButton#Primary {{
    background: {accent};
    border: 1px solid {accent};
    color: {accent_text};
    font-weight: 600;
    padding: 9px 18px;
}}
QPushButton#Primary:hover {{
    background: {accent_hover};
    border-color: {accent_hover};
    color: {accent_text};
}}
QPushButton#Primary:disabled {{
    background: {border};
    border-color: {border};
    color: {muted};
}}
QPushButton#Ghost {{
    background: transparent;
    border: 1px solid {border};
    color: {accent};
}}
QTabWidget::pane {{
    border: none;
    background: transparent;
}}
QTabBar::tab {{
    background: transparent;
    color: {muted};
    padding: 9px 20px;
    margin-right: 6px;
    border: none;
    border-bottom: 2px solid transparent;
    font-size: 13px;
}}
QTabBar::tab:selected {{
    color: {accent};
    border-bottom: 2px solid {accent};
    font-weight: 600;
}}
QTabBar::tab:hover {{
    color: {text};
}}
QProgressBar {{
    background: {alt};
    border: 1px solid {border};
    border-radius: 6px;
    height: 8px;
    text-align: center;
    font-size: 10px;
    color: transparent;
}}
QProgressBar::chunk {{
    background: {accent};
    border-radius: 6px;
}}
QTableWidget {{
    background: {card};
    border: 1px solid {border};
    border-radius: 8px;
    gridline-color: {border};
    selection-background-color: {soft};
    selection-color: {text};
    alternate-background-color: {alt};
}}
QHeaderView::section {{
    background: {alt};
    color: {muted};
    border: none;
    border-bottom: 1px solid {border};
    padding: 7px 8px;
    font-weight: 600;
}}
QTableWidget::item {{
    padding: 5px 8px;
    border: none;
}}
QListWidget {{
    background: {input_bg};
    border: 1px solid {border};
    border-radius: 8px;
    padding: 4px;
    outline: none;
}}
QListWidget::item {{
    padding: 6px 8px;
    border-radius: 6px;
}}
QListWidget::item:selected {{
    background: {soft};
    color: {text};
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {border};
    border-radius: 5px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: {muted};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QCheckBox {{
    spacing: 6px;
}}
QToolTip {{
    background: {card};
    color: {text};
    border: 1px solid {border};
    padding: 4px 6px;
}}
"""


def build_qss(dark: bool) -> str:
    colors = DARK if dark else LIGHT
    return _QSS_TEMPLATE.format(**colors)


def palette(dark: bool) -> dict:
    return dict(DARK if dark else LIGHT)
