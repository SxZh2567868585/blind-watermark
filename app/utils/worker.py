"""后台线程工具：把重计算移出 UI 线程，避免界面卡死；支持协作式取消。

取消机制：任务函数内部通过 progress 回调触发 CancelledError，
页面在收到 cancelled 信号后恢复界面状态。"""
from __future__ import annotations

import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal


class CancelledError(Exception):
    """任务被用户取消（内部信号，不展示给用户）。"""


class FunctionWorker(QThread):
    """在子线程中执行一个函数，并回传进度 / 结果 / 异常。

    被执行的函数签名：fn(progress: Callable[[float, str], None]) -> Any
    progress 的第一个参数是 0~1 的比例（或 0~100 的整数，均会被归一化）。
    """

    progress = Signal(int, str)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, fn: Callable[[Callable[[int, str], None]], Any], parent=None) -> None:
        super().__init__(parent)
        self._fn = fn
        self._cancel_flag = False

    def request_cancel(self) -> None:
        self._cancel_flag = True

    def run(self) -> None:  # noqa: D102
        def emit_progress(value: float, text: str) -> None:
            if self._cancel_flag:
                raise CancelledError()
            ratio = value / 100.0 if value > 1.0 else value
            self.progress.emit(int(max(0, min(100, ratio * 100))), str(text))

        try:
            result = self._fn(emit_progress)
        except CancelledError:
            self.cancelled.emit()
            return
        except Exception as exc:  # 把异常带回 UI 线程展示
            detail = traceback.format_exc(limit=3)
            self.failed.emit(f"{exc}\n\n{detail}")
            return
        self.succeeded.emit(result)
