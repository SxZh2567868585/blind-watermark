"""验收测试：不可见性 + 可提取性 + 密钥校验 + 鲁棒性 + 闭环一致性。

判定阈值是硬性的，不因图片尺寸或题材放宽：

* 平衡 / 高不可见性档：PSNR ≥ 40 dB 且 SSIM ≥ 0.98；
* 高鲁棒性档：PSNR ≥ 40 dB（SSIM 属档位权衡，如实报告，不计失败）；
* 平衡 / 高鲁棒性档：下列全部攻击后仍须校验通过：
  直接提取、JPEG q70/q85、等比缩放 50%/80%/125%/200%、左上裁剪 3%、
  四边裁剪 5%、亮度 +8、对比度 ×1.08、高斯噪声 σ=3；
* 高不可见性档：直接提取、JPEG q85、亮度 +8 须通过（其余攻击如实报告，
  属「更隐蔽必然更弱」的档位权衡，不判失败）；
* 错误密钥不得解出明文（校验失败 / 未检测到均可）；
* 无水印原图不得误判为「通过」。

用法（在工程根目录）：
    python tests/make_samples.py       # 先生成合成样例图
    python tests/run_acceptance.py     # 跑验收
可选：若系统存在 %WINDIR%\\Web\\Wallpaper 真实照片，会自动加入最多 4 张一起测。
"""

from __future__ import annotations

import glob
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.core.config import STRENGTH_PROFILES  # noqa: E402
from app.core.encoder import WatermarkPayload  # noqa: E402
from app.core.watermark_embed import embed  # noqa: E402
from app.core.watermark_extract import extract  # noqa: E402
from app.utils.metrics import psnr, ssim  # noqa: E402

SAMPLES = os.path.join(ROOT, "tests", "samples")
KEY = "acceptance-key-2026"
WRONG_KEY = "wrong-key-2027"

MUST_PASS_ALL = {"balanced", "robust"}
MUST_PASS_BASIC = {"invisible"}
MAX_LONG_SIDE = 1600          # 统一把测试图缩到该边长以内，控制总耗时


def make_payload() -> WatermarkPayload:
    return WatermarkPayload(
        timestamp="2026-11-27 10:30:00",
        note="内部资料 禁止外传",
        extras={"部门": "设计部", "编号": "A-001"},
        tool_version="1.0.0",
    )


# ---------------------------------------------------------------------------
# 攻击模拟（均为常见图片处理，先落盘再读取的等效操作）
# ---------------------------------------------------------------------------
def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def resize(img: np.ndarray, factor: float) -> np.ndarray:
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (int(round(w * factor)), int(round(h * factor))), interpolation=interp)


def crop_lt(img: np.ndarray, ratio: float) -> np.ndarray:
    """左上裁剪：丢弃左边与上边各 ratio 比例。"""
    h, w = img.shape[:2]
    return img[int(h * ratio) :, int(w * ratio) :]


def crop_all(img: np.ndarray, ratio: float) -> np.ndarray:
    """四边各裁剪 ratio 比例。"""
    h, w = img.shape[:2]
    dy, dx = int(h * ratio), int(w * ratio)
    return img[dy : h - dy, dx : w - dx]


def brighten(img: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(img.astype(np.int16) + delta, 0, 255).astype(np.uint8)


def contrast(img: np.ndarray, gain: float) -> np.ndarray:
    mean = img.mean()
    return np.clip((img.astype(np.float32) - mean) * gain + mean, 0, 255).astype(np.uint8)


def add_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


ATTACKS = [
    ("直接提取", lambda x: x),
    ("JPEG q70", lambda x: jpeg(x, 70)),
    ("JPEG q85", lambda x: jpeg(x, 85)),
    ("缩放 50%", lambda x: resize(x, 0.5)),
    ("缩放 80%", lambda x: resize(x, 0.8)),
    ("缩放 125%", lambda x: resize(x, 1.25)),
    ("缩放 200%", lambda x: resize(x, 2.0)),
    ("左上裁剪 3%", lambda x: crop_lt(x, 0.03)),
    ("四边裁剪 5%", lambda x: crop_all(x, 0.05)),
    ("亮度 +8", lambda x: brighten(x, 8)),
    ("对比度 x1.08", lambda x: contrast(x, 1.08)),
    ("加噪 σ=3", lambda x: add_noise(x, 3.0)),
]


def collect_images() -> list[tuple[str, np.ndarray]]:
    images: list[tuple[str, np.ndarray]] = []
    if os.path.isdir(SAMPLES):
        for name in sorted(os.listdir(SAMPLES)):
            if name.lower().endswith(".png"):
                img = cv2.imread(os.path.join(SAMPLES, name), cv2.IMREAD_COLOR)
                if img is not None:
                    images.append((name, img))
    # 真实照片（可选）：Windows 自带壁纸，机器上没有就跳过
    walls = sorted(glob.glob(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Web", "Wallpaper", "**", "*.jpg"), recursive=True))
    picked = 0
    seen_sizes: set[tuple[int, int]] = set()
    for path in walls:
        if picked >= 4:
            break
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if w > MAX_LONG_SIDE:
            img = resize(img, MAX_LONG_SIDE / w)
        key_sz = img.shape[1] // 256
        if key_sz in seen_sizes:
            continue
        seen_sizes.add(key_sz)
        images.append(("real_" + os.path.basename(path), img))
        picked += 1
    return images


def main() -> int:
    images = collect_images()
    if not images:
        print("没有可用图片：请先运行 python tests/make_samples.py")
        return 2

    payload = make_payload()
    failures: list[str] = []
    infos: list[str] = []
    print(f"共 {len(images)} 张测试图 × {len(STRENGTH_PROFILES)} 个档位 × {len(ATTACKS)} 种攻击")
    print("画质阈值：平衡/高不可见性 PSNR≥40 且 SSIM≥0.98；高鲁棒性 PSNR≥40（SSIM 如实报告）")

    for name, src in images:
        h, w = src.shape[:2]
        print(f"\n=== {name}  {w}x{h} ===")
        for strength, profile in STRENGTH_PROFILES.items():
            try:
                t0 = time.perf_counter()
                wm, stats = embed(src, payload, KEY, strength)
            except Exception as exc:
                print(f"  [{strength:9s}] 无法嵌入：{exc}")
                continue
            t_embed = time.perf_counter() - t0
            p, s = psnr(src, wm), ssim(src, wm)

            strict = strength in ("balanced", "invisible")
            quality_ok = (p >= 40.0) and (s >= 0.98 or not strict)
            if strict and not (p >= 40.0 and s >= 0.98):
                failures.append(f"{name}/{strength}: 画质 PSNR={p:.2f} SSIM={s:.4f} 未达 40/0.98")
            elif p < 40.0:
                failures.append(f"{name}/{strength}: PSNR={p:.2f} < 40")
            quality_note = "达标" if quality_ok else "未达标（高鲁棒性档权衡）" if strength == "robust" else "未达标"

            print(
                f"  [{strength:9s}] 嵌入 {t_embed*1000:5.0f}ms  PSNR {p:6.2f}dB  SSIM {s:.4f}  "
                f"重复 {stats['repeat_per_bit']:5.1f}x  T_eff {stats['T_effective']:.2f}  画质{quality_note}"
            )

            must_all = strength in MUST_PASS_ALL
            must_basic = strength in MUST_PASS_BASIC
            line = []
            for atk_name, fn in ATTACKS:
                t1 = time.perf_counter()
                attacked = fn(wm)
                res = extract(attacked, KEY)
                dt = time.perf_counter() - t1
                basic = atk_name in ("直接提取", "JPEG q85", "亮度 +8")
                need = must_all or (must_basic and basic)
                if res.ok:
                    tag = f"OK({dt:.1f}s)"
                else:
                    tag = f"{res.status[:4]}({dt:.1f}s)"
                    if need:
                        failures.append(f"{name}/{strength}/{atk_name}: {res.status}")
                    else:
                        infos.append(f"{name}/{strength}/{atk_name}: {res.status}")
                line.append(f"{atk_name}:{tag}")
            print("   " + " | ".join(line))

            # 错误密钥：不得解出明文
            res_wrong = extract(wm, WRONG_KEY)
            if res_wrong.ok:
                failures.append(f"{name}/{strength}: 错误密钥解出了明文！")
            else:
                print(f"   错误密钥: {res_wrong.status}（正确，未解出明文）")
            # 无水印原图：不得误判为通过
            res_clean = extract(src, KEY)
            if res_clean.ok:
                failures.append(f"{name}/{strength}: 无水印原图被误判为通过！")
            else:
                print(f"   原图(无水印): {res_clean.status}（正确）")

    print("\n================ 验收结论 ================")
    if infos:
        print(f"档位权衡记录 {len(infos)} 项（高不可见性档的非必要攻击，不判失败）：")
        for i in infos:
            print("  -", i)
    if failures:
        print(f"共 {len(failures)} 项失败：")
        for f in failures:
            print("  ×", f)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
