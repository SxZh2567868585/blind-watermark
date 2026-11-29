"""频域盲水印嵌入（Y 通道 + 8x8 正交 DCT + 关系型调制 + Reed-Solomon 纠错）。

算法说明
--------
1. 取 YCbCr 的 Y（亮度）通道，按 8x8 分块做正交 DCT（与 JPEG 网格一致，
   JPEG 重压缩不会破坏分块对齐，这是抗压缩的基础）；
2. 每块取 4 组中低频系数对 (c1, c2)，用差值 d = c1 - c2 承载 1 个比特槽；
3. 槽位按 ((by·32 + bx)·4 + p) mod 2048 线性取模映射到比特流
   [96 bit 同步图样 + RS(240,210) 码字]，每个比特在全图重复写入多次；
4. 密钥派生的扩频符号 s[j] ∈ {+1,-1} 决定信息比特的极性：sign(d) = s[j]·(2b-1)
   （同步区不乘符号）。只用差值符号，亮度平移与对比度增益不改变符号 —— 天然抗调色；
5. 只在 |d| 较小时把差值抬到 ±T（T 为强度参数）；|d| 很大且符号冲突时跳过该槽位；
6. 感知掩蔽：按 17x17 邻域局部标准差自适应调整 T（平滑区减弱、纹理区增强）；
   冗余度自适应：小图（重复次数少）适当增强，大图减弱；
7. 纠错：载荷由 RS(240,210) 保护，可纠正 15 字节错误（提取端另有 30 字节擦除能力），
   相比「只重复不纠错」的方案，同样冗余度下抗局部破坏能力强得多。

参数集中在 config.py：TILE_MX/TILE_MY/PAIRS_PER_BLOCK/COEFF_PAIRS/STRENGTH_PROFILES。
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .config import (
    ACTIVITY_FLOOR,
    ACTIVITY_FLAT_MIN,
    ACTIVITY_FLAT_REF,
    ACTIVITY_MAX,
    ACTIVITY_MIN,
    ACTIVITY_PERCENTILE,
    BLOCK_SIZE,
    MIN_REPEATS,
    PAIRS_PER_BLOCK,
    REP_REF,
    SIZE_FACTOR_MAX,
    SIZE_FACTOR_MIN,
    TOTAL_BITS,
    get_strength,
)
from .crypto import derive_seed, key_fingerprint, sign_sequence
from .dct import basis_flat, block_view, blocks_to_channel, unit_positions
from .encoder import (
    WatermarkError,
    WatermarkPayload,
    distinct_slots,
    encode_bits,
    slot_indices,
    slot_polarities,
    validate_payload,
)


def embed(
    bgr: np.ndarray,
    payload: WatermarkPayload,
    key: str,
    strength: str,
    progress=None,
) -> tuple[np.ndarray, dict]:
    """返回 (带水印 BGR 图, 统计信息)。不修改入参。

    progress: 可选回调 progress(ratio: float, text: str)。
    """
    key = (key or "").strip()
    if not key:
        raise WatermarkError("专属密钥不能为空")
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise WatermarkError("图片数据无效（需要 8 位 RGB 图像）")

    profile = get_strength(strength)
    h, w = bgr.shape[:2]
    validate_payload(payload)

    if progress is not None:
        progress(0.05, "准备载荷…")
    seed = derive_seed(key)
    payload = replace(payload, key_id=key_fingerprint(seed))   # 不修改调用方对象
    signs = sign_sequence(seed)                       # (SLOT_PERIOD,) ±1
    bits = encode_bits(payload, seed)                 # (TOTAL_BITS,)
    pol = slot_polarities(bits, signs)                # (SLOT_PERIOD,) ±1 / 0

    ycbcr = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycbcr[:, :, 0].astype(np.float32)

    # 边缘复制补齐到 8 的整数倍，保证网格与图片左上角对齐
    pad_h = (-h) % BLOCK_SIZE
    pad_w = (-w) % BLOCK_SIZE
    y_pad = cv2.copyMakeBorder(y, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)

    blocks, ny, nx = block_view(y_pad, 0, 0)
    n_blocks = blocks.shape[0]
    distinct = distinct_slots(nx, ny)
    reps = n_blocks * PAIRS_PER_BLOCK / TOTAL_BITS
    if distinct < TOTAL_BITS or reps < MIN_REPEATS:
        raise WatermarkError(
            f"图片分辨率过低（{w}×{h}）：每比特重复次数仅 {reps:.1f}，"
            f"低于可靠提取所需的 {MIN_REPEATS:g}。请使用更大的图片（建议 ≥ 640×480）。"
        )

    if progress is not None:
        progress(0.25, "变换到频域…")
    basis = basis_flat(unit_positions())              # (8, 64)
    flat = blocks.reshape(n_blocks, 64)
    coeffs = flat @ basis.T                           # (n, 8)

    k_idx = slot_indices(ny, nx)                      # (n, 4)
    polar = pol[k_idx]                                # (n, 4)，0 = 不承载信息

    # 感知掩蔽：17x17 邻域局部标准差衡量「视觉活跃度」
    if progress is not None:
        progress(0.45, "计算感知掩蔽…")
    mean_l = cv2.blur(y_pad, (17, 17))
    mean_sq = cv2.blur(y_pad * y_pad, (17, 17))
    local_std = np.sqrt(np.maximum(mean_sq - mean_l * mean_l, 0.0))
    activity = (
        local_std[: ny * BLOCK_SIZE, : nx * BLOCK_SIZE]
        .reshape(ny, BLOCK_SIZE, nx, BLOCK_SIZE)
        .transpose(0, 2, 1, 3)
        .reshape(n_blocks, -1)
        .mean(axis=1)
    )
    ref = max(float(np.percentile(activity, ACTIVITY_PERCENTILE)), ACTIVITY_FLOOR)
    alpha = np.clip(activity / ref, ACTIVITY_MIN, ACTIVITY_MAX).astype(np.float32)
    # 第二重掩蔽：绝对平坦参考。整图平坦的场景（渐变、天空、截图）里
    # 人眼对小块失真最敏感，按局部活跃度进一步压低强度。
    flat = np.clip(activity / ACTIVITY_FLAT_REF, ACTIVITY_FLAT_MIN, 1.0).astype(np.float32)
    alpha *= flat

    # 冗余度自适应：每比特重复次数（已通过 MIN_REPEATS 下限检查）
    size_factor = float(
        np.clip(np.sqrt(REP_REF / max(reps, 1e-6)), SIZE_FACTOR_MIN, SIZE_FACTOR_MAX)
    )
    T_block = (np.float32(profile.T * size_factor) * alpha)[:, None]   # (n, 1)
    limit = T_block * np.float32(profile.margin)

    if progress is not None:
        progress(0.65, "写入水印信号…")
    delta_coeff = np.zeros((n_blocks, PAIRS_PER_BLOCK, 2), dtype=np.float32)
    adjusted = np.zeros((n_blocks, PAIRS_PER_BLOCK), dtype=bool)
    skipped = np.zeros((n_blocks, PAIRS_PER_BLOCK), dtype=bool)
    populated = polar != 0

    for p in range(PAIRS_PER_BLOCK):
        c1 = coeffs[:, 2 * p]
        c2 = coeffs[:, 2 * p + 1]
        d = c1 - c2
        t = polar[:, p]
        active = populated[:, p]

        wrong_sign = np.sign(d) != t
        too_weak = np.abs(d) < T_block[:, 0]
        need = active & (wrong_sign | too_weak)
        cheap = need & (np.abs(d) <= limit[:, 0])

        new_d = np.where(cheap, t * T_block[:, 0], d)
        half = (new_d - d) * 0.5
        delta_coeff[:, p, 0] = half
        delta_coeff[:, p, 1] = -half
        adjusted[:, p] = cheap
        skipped[:, p] = need & ~cheap

    # 只对改动过的系数做逆变换（稀疏重建），无需整块 IDCT
    delta_blocks = np.zeros((n_blocks, 64), dtype=np.float32)
    for p in range(PAIRS_PER_BLOCK):
        row1, row2 = basis[2 * p], basis[2 * p + 1]
        delta_blocks += delta_coeff[:, p, 0:1] * row1[None, :]
        delta_blocks += delta_coeff[:, p, 1:2] * row2[None, :]

    blocks_new = blocks + delta_blocks.reshape(n_blocks, BLOCK_SIZE, BLOCK_SIZE)
    np.clip(blocks_new, 0.0, 255.0, out=blocks_new)

    y_pad[: ny * BLOCK_SIZE, : nx * BLOCK_SIZE] = blocks_to_channel(blocks_new, ny, nx)
    ycbcr[:, :, 0] = np.clip(y_pad[:h, :w], 0, 255).astype(np.uint8)
    out = cv2.cvtColor(ycbcr, cv2.COLOR_YCrCb2BGR)

    stats = {
        "slots_total": int(n_blocks * PAIRS_PER_BLOCK),
        "slots_adjusted": int(adjusted.sum()),
        "slots_skipped": int(skipped.sum()),
        "repeat_per_bit": float(reps),
        "strength": profile.key,
        "strength_label": profile.label,
        "T": profile.T,
        "T_effective": float(profile.T * size_factor),
        "size_factor": size_factor,
    }
    if progress is not None:
        progress(1.0, "嵌入完成")
    return out, stats
