"""图片 IO 层测试：格式往返、透明通道、灰度、16 位、EXIF 方向解析。

用法：python tests/test_image_io.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.core.encoder import WatermarkError, WatermarkPayload  # noqa: E402
from app.core.watermark_embed import embed  # noqa: E402
from app.core.watermark_extract import extract  # noqa: E402
from app.io.image_io import _exif_orientation, load_image, save_image  # noqa: E402

KEY = "io-test-key"


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("  [通过]", msg)


def make_photo(w: int = 800, h: int = 600, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(40, 200, w, dtype=np.uint8)[None, :]
    img[:, :, 1] = np.linspace(60, 180, h, dtype=np.uint8)[:, None]
    img[:, :, 2] = 120
    return np.clip(img.astype(np.int16) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)


def payload() -> WatermarkPayload:
    return WatermarkPayload(timestamp="2026-01-01 00:00:00", note="io", extras={"a": "1"})


def _write(path: str, data: bytes) -> str:
    with open(path, "wb") as fh:
        fh.write(data)
    return path


def _save(td: str, name: str, img: np.ndarray) -> str:
    p = os.path.join(td, name)
    cv2.imwrite(p, img)
    return p


def main() -> int:
    print("== 图片 IO ==")
    photo = make_photo()

    # 1) 各格式读入 + 嵌入 + 提取（导出统一 PNG，避免有损格式干扰判断）
    with tempfile.TemporaryDirectory() as td:
        for ext, enc in ((".png", ".png"), (".bmp", ".bmp"), (".webp", ".webp")):
            p = os.path.join(td, "src" + enc)
            cv2.imencode(enc, photo)[1].tofile(p)
            loaded = load_image(p)
            wm, _ = embed(loaded.bgr, payload(), KEY, "balanced")
            out = os.path.join(td, "out.png")
            save_image(out, wm, loaded.alpha, fmt="PNG")
            res = extract(load_image(out).bgr, KEY)
            check(res.ok, f"{ext} 读入 → 嵌入 → PNG 导出 → 提取")

    # 2) JPEG 导出后仍可提取（质量 95）
    with tempfile.TemporaryDirectory() as td:
        loaded = load_image(_save(td, "src.png", photo))
        wm, _ = embed(loaded.bgr, payload(), KEY, "balanced")
        out = os.path.join(td, "out.jpg")
        save_image(out, wm, loaded.alpha, fmt="JPEG", jpeg_quality=95)
        res = extract(load_image(out).bgr, KEY)
        check(res.ok, "JPEG(95) 导出 → 提取")

    # 3) 透明通道：写入 RGB，导出 PNG 保留 alpha，提取不受影响
    rgba = np.dstack([photo, np.full(photo.shape[:2], 200, np.uint8)])
    with tempfile.TemporaryDirectory() as td:
        loaded = load_image(_save(td, "src_rgba.png", rgba))
        check(loaded.has_alpha, "透明通道被保留")
        wm, _ = embed(loaded.bgr, payload(), KEY, "balanced")
        out = os.path.join(td, "out.png")
        save_image(out, wm, loaded.alpha, fmt="PNG")
        back = load_image(out)
        check(back.has_alpha and int(back.alpha.max()) == 200, "导出 PNG 保留透明度数值")
        res = extract(back.bgr, KEY)
        check(res.ok, "透明图嵌入 → 提取")

    # 4) 灰度图
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    with tempfile.TemporaryDirectory() as td:
        loaded = load_image(_save(td, "src_gray.png", gray))
        check("灰度图" in "".join(loaded.notes), "灰度图有转换说明")
        wm, _ = embed(loaded.bgr, payload(), KEY, "balanced")
        out = os.path.join(td, "out.png")
        save_image(out, wm, None, fmt="PNG")
        res = extract(load_image(out).bgr, KEY)
        check(res.ok, "灰度图嵌入 → 提取")

    # 5) 16 位图
    img16 = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.uint16) * 257
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "src16.png")
        cv2.imwrite(p, img16)
        loaded = load_image(p)
        check(loaded.source_depth == 16, "16 位图被识别")
        wm, _ = embed(loaded.bgr, payload(), KEY, "balanced")
        out = os.path.join(td, "out.png")
        save_image(out, wm, None, fmt="PNG")
        res = extract(load_image(out).bgr, KEY)
        check(res.ok, "16 位图嵌入 → 提取")

    # 6) EXIF 方向解析（手工构造 APP1/IFD0）
    entry = (0x0112).to_bytes(2, "big") + (3).to_bytes(2, "big") + (4).to_bytes(4, "big") + (6).to_bytes(2, "big") + b"\x00\x00"
    ifd = (1).to_bytes(2, "big") + entry + (0).to_bytes(4, "big")
    tiff = b"MM\x00\x2a" + (8).to_bytes(4, "big") + ifd
    app1 = b"\xff\xe1" + (len(tiff) + 10).to_bytes(2, "big") + b"Exif\x00\x00" + tiff
    jpeg_like = b"\xff\xd8" + app1 + b"\xff\xd9"
    with tempfile.TemporaryDirectory() as td:
        p = _write(os.path.join(td, "exif.jpg"), jpeg_like)
        check(_exif_orientation(p) == 6, "EXIF Orientation=6 解析正确")
        # 无 APP1 段的 JPEG → 默认值 1
        plain = _write(os.path.join(td, "plain.jpg"), b"\xff\xd8\xff\xd9")
        check(_exif_orientation(plain) == 1, "无 EXIF 的 JPEG 返回默认值")
        # 非 JPEG 魔数 → 默认值 1
        fake = _write(os.path.join(td, "fake.jpg"), b"\x89PNG\r\n\x1a\n")
        check(_exif_orientation(fake) == 1, "非 JPEG 文件返回默认值")

    # 7) 异常输入
    try:
        load_image(os.path.join(tempfile.gettempdir(), "no_such_file_xyz.png"))
        raise AssertionError("应报错")
    except WatermarkError:
        check(True, "不存在的文件友好报错")
    with tempfile.TemporaryDirectory() as td:
        p = _write(os.path.join(td, "broken.png"), b"not an image")
        try:
            load_image(p)
            raise AssertionError("应报错")
        except WatermarkError:
            check(True, "损坏文件友好报错")
        small = np.zeros((50, 50, 3), np.uint8)
        p2 = os.path.join(td, "small.png")
        cv2.imwrite(p2, small)
        try:
            load_image(p2)
            raise AssertionError("应报错")
        except WatermarkError:
            check(True, "过小图片友好报错")

    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
