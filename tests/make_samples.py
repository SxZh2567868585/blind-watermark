"""生成验收用的合成样例图片（不含任何真实个人信息）。

用法：python tests/make_samples.py
输出：tests/samples/*.png
"""

from __future__ import annotations

import os

import cv2
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")


def _value_noise(w: int, h: int, cell: int, rng) -> np.ndarray:
    """多尺度值噪声（双线性插值），用于模拟真实照片的纹理。"""
    gw, gh = max(2, w // cell), max(2, h // cell)
    grid = rng.normal(0.0, 1.0, size=(gh, gw, 3)).astype(np.float32)
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)


def make_texture(w: int, h: int, seed: int, textured: bool = False) -> np.ndarray:
    """构造接近自然照片的合成图：渐变 + 色块 + 多尺度纹理 + 细颗粒。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = 90 + 70 * (xx / w) + 30 * np.sin(yy / 37.0)
    base[:, :, 1] = 110 + 55 * (yy / h) + 25 * np.cos(xx / 53.0)
    base[:, :, 2] = 130 + 45 * ((xx + yy) / (w + h))

    # 若干柔和色块 / 圆形，模拟自然场景的结构
    canvas = base.copy()
    for _ in range(18):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(min(w, h) // 20, min(w, h) // 5))
        color = rng.integers(40, 230, size=3).tolist()
        overlay = canvas.copy()
        cv2.circle(overlay, (cx, cy), r, color, -1, lineType=cv2.LINE_AA)
        canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)

    # 细节纹理：真实照片在 8x8 尺度上通常有 10~40 的局部标准差
    amp = 20.0 if textured else 5.0
    detail = np.zeros((h, w, 3), dtype=np.float32)
    for cell, weight in ((64, 1.0), (24, 0.7), (9, 0.5)):
        detail += _value_noise(w, h, cell, rng) * weight
    detail = detail / max(float(detail.std()), 1e-6) * amp
    canvas = canvas + detail

    # 细颗粒
    grain = rng.normal(0.0, 4.0, size=(h, w, 1))
    canvas = np.clip(canvas + grain, 0, 255).astype(np.uint8)
    return canvas


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    sizes = [
        (1920, 1080, "sample_1920x1080.png", True),
        (1280, 720, "sample_1280x720.png", True),
        (640, 480, "sample_640x480.png", False),
    ]
    for idx, (w, h, name, textured) in enumerate(sizes):
        img = make_texture(w, h, seed=100 + idx, textured=textured)
        path = os.path.join(OUT_DIR, name)
        cv2.imwrite(path, img)
        print(f"已生成 {path}  ({w}x{h})")


if __name__ == "__main__":
    main()
