"""频域盲水印提取与校验。

流程
----
1. 缩放搜索（由粗到细，不依赖图像内容）：
   第一轮在接收图左上角的原生分辨率裁剪区域（PROBE_CROP_PASS1）上，按还原系数 u
   以 SCALE_STEP1 为步长扫描 1/SCALE_MAX ~ 1/SCALE_MIN；第二、三轮在候选附近逐步
   细化（大窗 PROBE_CROP → 全图），最后在全图上尝试解码。步长设计保证扫描量化
   误差引起的网格漂移 ≤ ~2px，使正确缩放的同步得分始终显著高于噪声峰值；
2. 软信息聚合：每块取 4 组中低频系数对做差值 d，软投票 v = clip(d / T_REF, -1, 1)，
   按槽位映射聚合（扩频解调）；
3. 同步：96 bit 固定同步图样与软信息做循环移位相关（FFT 加速），得分用滑动窗口
   标准差归一（幅值无关，强弱档位统一判定），确定裁剪造成的槽位循环移位；
4. 解调与纠错：信息区比特乘上密钥扩频符号得到码字比特 → RS(240,210) 译码
   （按字节可靠度标记擦除，最多 30 字节擦除 / 15 字节错误）→ 还原载荷容器；
5. 校验：魔数 → ChaCha20 解密 → zlib 解压 → JSON → 密钥指纹比对 → 字段输出。

裁剪的处理：裁剪会使 8x8 网格产生 0~7 像素的整体位移（相位）并把比特槽整体循环
移位（由同步相关恢复）。若缩放搜索未能直接解码，对最优假设与 u=1.0 做 64 相位
全扫描以覆盖任意相位（纯裁剪场景优先）。

状态语义
--------
- ok      ：全部校验通过，返回载荷与置信度；
- failed  ：检测到明显的同步信号但载荷校验失败（密钥不正确，或图片损伤较重）；
- not_found：未检测到本工具的水印信号。

密钥错误时：同步图样不依赖密钥，仍可被检测到（因此报告「校验失败」而非「未检测到」），
但信息区解调结果等价于噪声，RS 纠错与解密均无法通过，不会解出任何明文。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import (
    BLOCK_SIZE,
    ERASURE_SCHEDULE,
    PAIRS_PER_BLOCK,
    PROBE_CROP,
    PROBE_CROP_PASS1,
    REFINE2_SPAN,
    REFINE2_STEP,
    REFINE2_TOP,
    REFINE_SPAN,
    REFINE_STEP,
    REFINE_TOP,
    RESAMPLE_PIXEL_CAP,
    RS_PARITY,
    SCALE_MAX,
    SCALE_MIN,
    SCALE_STEP1,
    SHIFT_CANDIDATES,
    SLOT_PERIOD,
    SYNC_BITS,
    SYNC_SCORE_MIN,
    T_REF,
    TILE_MX,
    TILE_MY,
    TOOL_NAME,
    TOTAL_BITS,
)
from .crypto import derive_seed, key_fingerprint, sign_sequence
from .dct import basis_flat, block_view, unit_positions
from .encoder import SYNC_POLARITY, WatermarkError, decode_framed, slot_indices
from .ecc import rs_decode

TILE_PX_X = TILE_MX * BLOCK_SIZE       # 256 像素
TILE_PX_Y = TILE_MY * BLOCK_SIZE       # 128 像素


@dataclass
class ExtractResult:
    status: str                      # "ok" | "failed" | "not_found"
    payload: dict | None = None
    confidence: float = 0.0          # 0~1（纠错后与硬判决的一致率）
    message: str = ""
    key_matched: bool = False
    details: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


# ---------------------------------------------------------------------------
# 软信息与同步得分
# ---------------------------------------------------------------------------
def _soft_votes(y: np.ndarray, oy: int, ox: int, basis: np.ndarray) -> np.ndarray | None:
    """一个相位下的软信息（按槽位聚合）；可用水印槽位不足时返回 None。"""
    blocks, ny, nx = block_view(y, oy, ox)
    if blocks is None:
        return None
    if min(nx, TILE_MX) * min(ny, TILE_MY) * PAIRS_PER_BLOCK < TOTAL_BITS:
        return None

    n_blocks = blocks.shape[0]
    coeffs = blocks.reshape(n_blocks, 64) @ basis.T        # (n, 8)
    d = coeffs[:, 0::2] - coeffs[:, 1::2]                  # (n, 4)
    votes = np.clip(d / T_REF, -1.0, 1.0).astype(np.float32)

    flat_slot = slot_indices(ny, nx).ravel()
    total = np.bincount(flat_slot, minlength=SLOT_PERIOD).astype(np.float64)
    vsum = np.bincount(flat_slot, weights=votes.ravel(), minlength=SLOT_PERIOD)
    return vsum / np.maximum(total, 1e-6)


_tpl_fft_cache: np.ndarray | None = None


def _tpl_fft() -> np.ndarray:
    global _tpl_fft_cache
    if _tpl_fft_cache is None:
        _tpl_fft_cache = np.conj(np.fft.rfft(SYNC_POLARITY.astype(np.float64), n=SLOT_PERIOD))
    return _tpl_fft_cache


def _sync_scores(soft: np.ndarray) -> np.ndarray:
    """幅值无关的同步得分：score[s] = Σ tpl[i]·soft[(i+s)] / (W·σ_s)。

    σ_s 是窗口 {(i+s) : i<W}（循环）内 soft 的标准差。同步对齐时 soft ≈ A·tpl，
    得分 ≈ 1（与水印强弱无关）；无水印时得分是零均值噪声。
    """
    period = soft.size
    tpl = SYNC_POLARITY.astype(np.float64)
    raw = np.fft.irfft(np.fft.rfft(soft) * _tpl_fft(), n=period)

    c1 = np.concatenate(([0.0], np.cumsum(soft)))
    c2 = np.concatenate(([0.0], np.cumsum(soft * soft)))
    s = np.arange(period)
    hi = s + SYNC_BITS
    w1 = c1[np.minimum(hi, period)] - c1[s] + np.where(hi > period, c1[hi - period], 0.0)
    w2 = c2[np.minimum(hi, period)] - c2[s] + np.where(hi > period, c2[hi - period], 0.0)
    mean_w = w1 / SYNC_BITS
    var_w = np.maximum(w2 / SYNC_BITS - mean_w * mean_w, 1e-9)

    tpl_mean = float(tpl.mean())
    centered = raw - tpl_mean * w1
    return centered / (np.sqrt(var_w) * SYNC_BITS)


# ---------------------------------------------------------------------------
# 解调与纠错
# ---------------------------------------------------------------------------
def _try_decode(
    soft: np.ndarray, shift: int, signs: np.ndarray, seed: bytes, fingerprint: str
) -> tuple[dict, float] | None:
    """按给定循环移位解调并纠错解码。成功返回 (payload, confidence)。

    注意：密钥扩频符号按「比特位（未旋转的槽位号）」索引——嵌入时极性 =
    比特极性 × 符号[比特位]；裁剪只是把物理槽位旋转了 shift，符号归属不变。
    """
    idx = (np.arange(TOTAL_BITS) + shift) % soft.size
    aligned = soft[idx]

    c = signs[SYNC_BITS:TOTAL_BITS] * aligned[SYNC_BITS:]
    hard = (c > 0).astype(np.uint8)
    word = np.packbits(hard).tobytes()
    byte_rel = np.abs(c).reshape(-1, 8).min(axis=1)
    order = np.argsort(byte_rel)

    for m in ERASURE_SCHEDULE:
        erase = order[:m] if m > 0 else None
        fixed = rs_decode(np.frombuffer(word, dtype=np.uint8), RS_PARITY, erase)
        if fixed is None:
            continue
        try:
            payload = decode_framed(fixed.tobytes(), seed, fingerprint)
        except WatermarkError:
            continue
        corrected_bits = np.unpackbits(fixed)
        confidence = float(np.mean(corrected_bits == hard))
        return payload, confidence
    return None


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def extract(bgr: np.ndarray, key: str, progress=None) -> ExtractResult:
    """从图片中提取并校验水印。

    progress: 可选回调 progress(ratio: float, text: str)。
    """
    key = (key or "").strip()
    if not key:
        raise WatermarkError("提取时需要填写嵌入时使用的专属密钥")
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise WatermarkError("图片数据无效（需要 8 位 RGB 图像）")

    seed = derive_seed(key)
    signs = sign_sequence(seed).astype(np.float64)
    fingerprint = key_fingerprint(seed)
    basis = basis_flat(unit_positions())

    y_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
    h, w = y_full.shape[:2]
    if min(h, w) < TILE_PX_Y:
        return ExtractResult(
            status="not_found",
            message="图片过小，无法完成水印检测。",
        )

    best_score = -1.0
    best_info: dict = {}
    result_holder: dict = {}

    def evaluate(soft, fx, fy, oy, ox, attempt_decode=True) -> float:
        """评估软信息的同步得分；得分达标时尝试解码。返回最高同步得分。"""
        nonlocal best_score, best_info
        scores = _sync_scores(soft)
        top = np.argsort(scores)[::-1][:SHIFT_CANDIDATES]
        top_score = float(scores[top[0]])
        if top_score > best_score:
            best_score = top_score
            best_info = {
                "scale_undo": (round(fx, 4), round(fy, 4)),
                "phase": (oy, ox),
                "shift": int(top[0]),
                "sync_score": round(top_score, 4),
            }
        if attempt_decode and top_score >= SYNC_SCORE_MIN:
            for shift in top:
                if scores[shift] < SYNC_SCORE_MIN:
                    continue
                got = _try_decode(soft, int(shift), signs, seed, fingerprint)
                if got is not None:
                    payload, confidence = got
                    details = {
                        "scale_undo": (round(fx, 4), round(fy, 4)),
                        "phase": (oy, ox),
                        "shift": int(shift),
                        "sync_score": round(float(scores[shift]), 4),
                    }
                    if progress is not None:
                        progress(1.0, "提取完成")
                    result_holder["result"] = ExtractResult(
                        status="ok",
                        payload=payload,
                        confidence=confidence,
                        key_matched=True,
                        message="校验通过",
                        details=details,
                    )
                    return top_score
        return top_score

    def full_resample(fx: float, fy: float) -> np.ndarray | None:
        if float(w * fx) * float(h * fy) > RESAMPLE_PIXEL_CAP:
            return None
        nw = max(BLOCK_SIZE * 2, int(round(w * fx)))
        nh = max(BLOCK_SIZE * 2, int(round(h * fy)))
        interp = cv2.INTER_AREA if fx * fy < 1.0 else cv2.INTER_CUBIC
        return cv2.resize(y_full, (nw, nh), interpolation=interp)

    # 探针：接收图左上角的原生分辨率裁剪区域（不做降采样！
    # 水印的 8x8 块网格与像素一一对应，任何先降采样都会破坏槽位映射）。
    # 粗扫描用小窗口（快），细化用大窗口（稳）。
    probe_small = y_full[: min(h, PROBE_CROP_PASS1), : min(w, PROBE_CROP_PASS1)]
    probe_large = y_full[: min(h, PROBE_CROP), : min(w, PROBE_CROP)]

    def crop_resample(crop: np.ndarray, u: float) -> np.ndarray | None:
        pw, ph = crop.shape[1], crop.shape[0]
        nw = max(TILE_PX_X, int(round(pw * u)))
        nh = max(TILE_PX_Y, int(round(ph * u)))
        if nw * nh > RESAMPLE_PIXEL_CAP:
            return None
        interp = cv2.INTER_AREA if u < 1.0 else cv2.INTER_CUBIC
        return cv2.resize(crop, (nw, nh), interpolation=interp)

    def probe_eval(u: float, attempt=True) -> float:
        yw = crop_resample(probe_small, u)
        if yw is None:
            return -1.0
        soft = _soft_votes(yw, 0, 0, basis)
        if soft is None:
            return -1.0
        return evaluate(soft, u, u, 0, 0, attempt_decode=attempt)

    # ---- 第一轮：小探针密集扫描（u 上均匀，步长 0.003）；u=1.0 最常见，放最前 ----
    us = [1.0] + [
        float(u)
        for u in np.arange(1.0 / SCALE_MAX, 1.0 / SCALE_MIN + 1e-9, SCALE_STEP1)
        if abs(u - 1.0) > 1e-9
    ]
    candidates: list[tuple[float, float]] = []      # (得分, 还原系数 u)
    n1 = len(us)
    for i, u in enumerate(us):
        if progress is not None and i % 24 == 0:
            progress(0.3 * i / n1, f"缩放扫描 {i + 1}/{n1}（步长 {SCALE_STEP1:.1%}）")
        sc = probe_eval(float(u))
        candidates.append((sc, float(u)))
        if result_holder.get("result") is not None:
            return result_holder["result"]

    # ---- 第二轮：候选附近 ±REFINE_SPAN（大探针，带解码尝试）----
    candidates.sort(reverse=True)
    refined: list[tuple[float, float]] = []
    n2 = REFINE_TOP * 9
    done = 0
    for _, u0 in candidates[:REFINE_TOP]:
        for du in np.arange(-REFINE_SPAN, REFINE_SPAN + 1e-9, REFINE_STEP):
            u = u0 + float(du)
            if u <= 0:
                continue
            if progress is not None and done % 4 == 0:
                progress(0.55 + 0.2 * done / max(n2, 1), f"缩放细化：{1.0 / u:.4f}")
            done += 1
            yw = crop_resample(probe_large, u)
            if yw is None:
                continue
            soft = _soft_votes(yw, 0, 0, basis)
            if soft is None:
                continue
            refined.append((evaluate(soft, u, u, 0, 0, attempt_decode=True), u))
            if result_holder.get("result") is not None:
                return result_holder["result"]

    # ---- 第三轮：最优缩放在全图上评估并解码 ----
    refined.sort(reverse=True)
    finals: list[tuple[float, float]] = []
    third = refined[:REFINE2_TOP] if refined else candidates[:1]
    n3 = max(len(third) * 7, 1)
    done = 0
    for _, u0 in third:
        for du in np.arange(-REFINE2_SPAN, REFINE2_SPAN + 1e-9, REFINE2_STEP):
            u = u0 + float(du)
            if u <= 0:
                continue
            if progress is not None and done % 3 == 0:
                progress(0.75 + 0.15 * done / max(n3, 1), f"全图验证：缩放 {1.0 / u:.4f}")
            done += 1
            y = full_resample(u, u)
            if y is None:
                continue
            soft = _soft_votes(y, 0, 0, basis)
            if soft is None:
                continue
            finals.append((evaluate(soft, u, u, 0, 0, attempt_decode=True), u))
            if result_holder.get("result") is not None:
                return result_holder["result"]

    # ---- 第四轮：对最优假设做全相位扫描（对抗裁剪的任意网格位移）----
    # 纯裁剪（未缩放）是最常见的失败场景，u=1.0 优先扫描
    finals.sort(reverse=True)
    sweep_u = finals[0][1] if finals else (candidates[0][1] if candidates else 1.0)
    sweep_plan = [1.0] if sweep_u == 1.0 else [1.0, sweep_u]
    for i, u in enumerate(sweep_plan):
        if progress is not None:
            progress(0.9 + 0.05 * i, f"相位搜索：缩放 {1.0 / u:.3f}")
        y = y_full if u == 1.0 else full_resample(u, u)
        if y is None:
            continue
        for oy in range(BLOCK_SIZE):
            for ox in range(BLOCK_SIZE):
                soft = _soft_votes(y, oy, ox, basis)
                if soft is None:
                    continue
                evaluate(soft, u, u, oy, ox, attempt_decode=True)
                if result_holder.get("result") is not None:
                    return result_holder["result"]

    if progress is not None:
        progress(1.0, "搜索完成")

    details = dict(best_info)
    if best_score >= SYNC_SCORE_MIN:
        msg = (
            "校验失败：检测到本工具的水印信号，但载荷校验未通过。"
            "常见原因：密钥不正确，或图片被严重压缩/裁剪/处理。"
        )
        return ExtractResult(status="failed", message=msg, details=details, confidence=0.0)
    msg = (
        "未检测到有效水印。可能原因：密钥错误、图片经过严重压缩/裁剪/重拍，"
        f"或该图不是由「{TOOL_NAME}」嵌入的水印图。"
    )
    if best_score >= SYNC_SCORE_MIN * 0.7:
        msg += "（存在微弱疑似信号，可信度低）"
    return ExtractResult(status="not_found", message=msg, details=details, confidence=0.0)
