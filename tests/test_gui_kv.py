"""GUI 关键交互回归测试（离屏）：自定义字段的「真实点击路径」往返。

回归背景：add_btn.clicked 信号会把 bool 参数传入 add_row(key=...)，
导致 QLineEdit(bool) 类型错误、行永远添加不了（Qt 静默吞掉异常）。
本测试必须通过真实 .click() 触发，防止再次回归。

用法：python tests/test_gui_kv.py
"""

from __future__ import annotations

import os
import sys
import tempfile

os.environ["QT_QPA_PLATFORM"] = "offscreen"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton  # noqa: E402

from app.io.image_io import load_image, save_image  # noqa: E402
from app.ui.embed_page import EmbedPage  # noqa: E402
from app.ui.extract_page import ExtractPage  # noqa: E402
from app.ui.widgets import KVEditor  # noqa: E402
from app.utils.settings import AppSettings  # noqa: E402

KEY = "kv-regression-key"


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("  [通过]", msg)


def kv_button(editor: KVEditor) -> QPushButton:
    return next(b for b in editor.findChildren(QPushButton) if "添加字段" in b.text())


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    settings = AppSettings()

    # 1) KVEditor：真实点击添加行并填写
    kv = KVEditor()
    check(len(kv._rows) == 0, "初始无字段行")
    add_btn = kv_button(kv)
    add_btn.click()
    check(len(kv._rows) == 1, "真实点击「+ 添加字段」新增一行")
    rows = kv._rows
    rows[0][0].setText("编号")
    rows[0][1].setText("A-001")
    add_btn.click()
    kv._rows[1][0].setText("部门")
    kv._rows[1][1].setText("设计部")
    add_btn.click()
    kv._rows[2][0].setText("归属")
    kv._rows[2][1].setText("某某公司")
    got = kv.pairs()
    check(got == {"编号": "A-001", "部门": "设计部", "归属": "某某公司"}, f"pairs() 读取全部字段：{got}")
    kv._rows[2][0].setText("")
    check(kv.pairs() == {"编号": "A-001", "部门": "设计部"}, "键名留空的行被忽略")
    del_btn = None
    for b in kv._rows[1][2].findChildren(QPushButton):
        if "删除" in b.text():
            del_btn = b
    del_btn.click()
    check(kv.pairs() == {"编号": "A-001"}, "真实点击「删除」移除对应行")

    # 2) 完整界面闭环：嵌入页（真实点击添加字段）→ 导出 → 提取页还原
    rng = np.random.default_rng(11)
    img = np.zeros((600, 900, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(40, 200, 900, dtype=np.uint8)[None, :]
    img[:, :, 1] = np.linspace(60, 180, 600, dtype=np.uint8)[:, None]
    img[:, :, 2] = 110
    img = np.clip(img.astype(np.int16) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    with tempfile.TemporaryDirectory() as td:
        src_path = os.path.join(td, "src.png")
        cv2.imwrite(src_path, img)

        embed_page = EmbedPage(settings, dark=False)
        embed_page._set_loaded(load_image(src_path))
        embed_page.key_edit.setText(KEY)
        embed_page.note_edit.setPlainText("回归测试")
        # 通过真实点击添加两组字段并填写
        add_btn2 = kv_button(embed_page.kv_editor)
        add_btn2.click()
        embed_page.kv_editor._rows[0][0].setText("编号")
        embed_page.kv_editor._rows[0][1].setText("T-99")
        add_btn2.click()
        embed_page.kv_editor._rows[1][0].setText("密级")
        embed_page.kv_editor._rows[1][1].setText("内部")
        out_path = os.path.join(td, "out.png")
        embed_page.out_edit.setText(out_path)

        loop = QEventLoop()
        done = {}
        embed_page._start_embed()
        assert embed_page._worker is not None, "嵌入 worker 未启动"
        embed_page._worker.succeeded.connect(lambda r: done.update(ok=True) or loop.quit())
        embed_page._worker.failed.connect(lambda m: done.update(ok=False, msg=m) or loop.quit())
        QTimer.singleShot(60000, loop.quit)
        loop.exec()
        check(done.get("ok"), f"嵌入成功（含自定义字段）" + ("" if done.get("ok") else f"：{done.get('msg')}"))

        extract_page = ExtractPage(settings, dark=False)
        extract_page._add_paths([out_path])
        extract_page.key_edit.setText(KEY)
        loop2 = QEventLoop()
        res_holder = {}
        extract_page._start_extract()
        assert extract_page._worker is not None
        extract_page._worker.succeeded.connect(
            lambda payload: res_holder.update(results=payload["results"]) or loop2.quit()
        )
        extract_page._worker.failed.connect(lambda m: res_holder.update(fail=m) or loop2.quit())
        QTimer.singleShot(60000, loop2.quit)
        loop2.exec()
        _, res = res_holder["results"][0]
        check(res.ok, "提取校验通过")
        p = res.payload
        check(
            p["extras"] == {"编号": "T-99", "密级": "内部"} and p["note"] == "回归测试",
            f"自定义字段完整还原：{p['extras']}",
        )

    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
