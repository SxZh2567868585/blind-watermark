"""打包入口（PyInstaller 使用）。

开发时也可直接用：python launch.py

附带 --selftest：不打开界面，跑一次「嵌入→提取」闭环并把结果写入临时文件，
用于验证打包产物是否完整（返回码 0 表示通过）。
"""

from __future__ import annotations

import sys


def _selftest() -> int:
    import os
    import tempfile

    import numpy as np

    from app.core.encoder import WatermarkPayload
    from app.core.watermark_embed import embed
    from app.core.watermark_extract import extract

    log_path = os.path.join(tempfile.gettempdir(), "blind_watermark_selftest.txt")
    try:
        rng = np.random.default_rng(7)
        h, w = 600, 800
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, 0] = np.linspace(40, 200, w, dtype=np.uint8)[None, :]
        img[:, :, 1] = np.linspace(60, 180, h, dtype=np.uint8)[:, None]
        img[:, :, 2] = 120
        img = np.clip(img.astype(np.int16) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)

        payload = WatermarkPayload(
            timestamp="2026-01-01 00:00:00", note="selftest", extras={"k": "v"}
        )
        wm, stats = embed(img, payload, "selftest-key", "balanced")
        res = extract(wm, "selftest-key")
        ok = res.ok and (res.payload or {}).get("note") == "selftest"
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(
                f"ok={ok}\nstatus={res.status}\nconfidence={res.confidence:.4f}\n"
                f"repeat={stats['repeat_per_bit']:.1f}\n"
            )
        return 0 if ok else 1
    except Exception as exc:  # 打包验证时把异常写盘
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(f"exception={exc!r}\n")
        return 2


def main() -> int:
    if "--selftest" in sys.argv:
        return _selftest()

    from app.main import main as app_main

    return app_main()


if __name__ == "__main__":
    sys.exit(main())
