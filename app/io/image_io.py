"""图片读写、格式校验、EXIF 方向与通道策略。

策略说明
--------
* 读入统一转为 8 位 BGR；透明通道单独保留（水印写入 RGB，透明区不参与）；
* 16 位图按比例缩放到 8 位；灰度图转 RGB 处理（界面会提示）；
* JPEG 若带 EXIF Orientation，会先按其物理旋转到「正立」方向再处理，
  这样导出的 PNG 在任何查看器里方向都正确（导出为重新编码，不写 EXIF）；
* JPEG 的 EXIF 解析是内置的极简实现（只读 IFD0 的 Orientation 标签），不依赖 Pillow。
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.config import IMAGE_EXTS, MAX_PIXELS, MIN_IMAGE_SIDE
from ..core.encoder import WatermarkError

EXPORT_FORMATS = ("PNG", "JPEG")


@dataclass
class LoadedImage:
    path: str
    bgr: np.ndarray
    alpha: np.ndarray | None
    width: int
    height: int
    source_depth: int
    notes: list[str]

    @property
    def has_alpha(self) -> bool:
        return self.alpha is not None


# ---------------------------------------------------------------------------
# 极简 EXIF Orientation 读取（仅 JPEG）
# ---------------------------------------------------------------------------
def _parse_orientation_tiff(data: bytes, off: int) -> int:
    if off + 8 > len(data):
        return 1
    bo = data[off : off + 2]
    if bo == b"II":
        endian = "<"
    elif bo == b"MM":
        endian = ">"
    else:
        return 1
    try:
        (ifd0,) = struct.unpack(endian + "I", data[off + 4 : off + 8])
        (count,) = struct.unpack(endian + "H", data[off + ifd0 : off + ifd0 + 2])
    except struct.error:
        return 1
    for i in range(count):
        entry = off + ifd0 + 2 + i * 12
        if entry + 12 > len(data):
            break
        tag, typ = struct.unpack(endian + "HH", data[entry : entry + 4])
        if tag != 0x0112:               # Orientation
            continue
        (value,) = struct.unpack(endian + "H", data[entry + 8 : entry + 10])
        return value if 1 <= value <= 8 else 1
    return 1


def _exif_orientation(path: str) -> int:
    try:
        with open(path, "rb") as fh:
            data = fh.read(256 * 1024)  # EXIF 位于文件头部，读前 256KB 足够
    except OSError:
        return 1
    if data[:2] != b"\xff\xd8":
        return 1
    i = 2
    while i + 4 < len(data):
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker == 0xD9 or marker == 0xDA:  # EOI / SOS
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            i += 2
            continue
        seg_len = int.from_bytes(data[i + 2 : i + 4], "big")
        if marker == 0xE1 and data[i + 4 : i + 10] == b"Exif\x00\x00":
            return _parse_orientation_tiff(data, i + 10)
        i += 2 + max(seg_len, 2)
    return 1


def _apply_orientation(img: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 2:
        return cv2.flip(img, 1)
    if orientation == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(img, 0)
    if orientation == 5:
        return cv2.flip(np.transpose(img, (1, 0, 2)), 1)
    if orientation == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(np.transpose(img, (1, 0, 2)), 0)
    if orientation == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def load_image(path: str) -> LoadedImage:
    """读取图片并统一为 8 位 BGR（透明通道单独保留）。"""
    if not path or not os.path.isfile(path):
        raise WatermarkError(f"文件不存在：{path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in IMAGE_EXTS:
        raise WatermarkError(f"不支持的图片格式：{ext}（支持 PNG/BMP/JPG/JPEG/WebP）")
    if os.path.getsize(path) == 0:
        raise WatermarkError("文件为空。")

    raw = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise WatermarkError("图片无法解码，文件可能已损坏或格式不受支持。")

    notes: list[str] = []
    source_depth = 8
    if img.dtype == np.uint16:
        source_depth = 16
        notes.append("16 位图已按比例转换为 8 位处理")
        img = (img.astype(np.float32) / 257.0).round().clip(0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        raise WatermarkError(f"不支持的像素位深：{img.dtype}")

    if ext in (".jpg", ".jpeg"):
        orientation = _exif_orientation(path)
        if orientation != 1:
            img = _apply_orientation(img, orientation)
            notes.append(f"已按 EXIF 方向标记（{orientation}）旋转到正立方向")

    alpha = None
    if img.ndim == 2:
        notes.append("灰度图已转换为 RGB 处理")
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3].copy()
        bgr = img[:, :, :3].copy()
        notes.append("保留透明通道，水印写入 RGB 通道")
    elif img.shape[2] == 3:
        bgr = img.copy()
    elif img.shape[2] == 1:
        bgr = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    else:
        raise WatermarkError("不支持的通道数，仅支持灰度/RGB/带透明通道图片")

    h, w = bgr.shape[:2]
    if min(h, w) < MIN_IMAGE_SIDE:
        raise WatermarkError(
            f"图片尺寸过小（{w}×{h}）：单边至少 {MIN_IMAGE_SIDE} 像素，"
            "且建议 ≥ 640×480 以保证水印可靠。"
        )
    if h * w > MAX_PIXELS:
        raise WatermarkError(
            f"图片过大（{w}×{h}，超过 {MAX_PIXELS // 100_000_000} 亿像素），请先缩小再处理。"
        )

    return LoadedImage(
        path=path,
        bgr=bgr,
        alpha=alpha,
        width=w,
        height=h,
        source_depth=source_depth,
        notes=notes,
    )


def save_image(
    path: str,
    bgr: np.ndarray,
    alpha: np.ndarray | None = None,
    fmt: str = "PNG",
    jpeg_quality: int = 95,
) -> str:
    """保存图片（自动创建目录）。返回最终路径。"""
    fmt = (fmt or "PNG").upper()
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)

    if fmt in ("JPG", "JPEG"):
        # JPEG 不支持透明：先把透明区域合成到白底，避免出现黑块
        img = bgr
        if alpha is not None:
            a = (alpha.astype(np.float32) / 255.0)[:, :, None]
            img = (bgr.astype(np.float32) * a + 255.0 * (1.0 - a)).round().astype(np.uint8)
        ok, buf = cv2.imencode(
            ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 50, 100))]
        )
    else:
        img = bgr
        if alpha is not None:
            img = np.dstack([bgr, alpha])
        ok, buf = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])

    if not ok:
        raise WatermarkError("图片编码失败，请检查导出路径与格式")
    buf.tofile(path)
    return path


def suggest_export_path(src_path: str, fmt: str) -> str:
    base, _ = os.path.splitext(src_path)
    ext = ".jpg" if fmt.upper() in ("JPG", "JPEG") else ".png"
    candidate = f"{base}_wm{ext}"
    index = 1
    while os.path.exists(candidate):
        candidate = f"{base}_wm({index}){ext}"
        index += 1
    return candidate
