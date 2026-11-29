"""8x8 正交 DCT / IDCT 与分块工具。

只使用 Y 通道 + 8x8 分块：与 JPEG 的量化网格完全一致，
因此 JPEG 压缩不会破坏分块对齐，是本方案抗压缩的基础。
"""

from __future__ import annotations

import numpy as np

from .config import BLOCK_SIZE

_D: np.ndarray | None = None


def dct_matrix() -> np.ndarray:
    """正交归一化的 8x8 DCT-II 变换矩阵 D（C = D·B·Dᵀ）。"""
    global _D
    if _D is None:
        u = np.arange(BLOCK_SIZE)[:, None]
        x = np.arange(BLOCK_SIZE)[None, :]
        mat = np.cos((2.0 * x + 1.0) * u * np.pi / (2.0 * BLOCK_SIZE)) * np.sqrt(
            2.0 / BLOCK_SIZE
        )
        mat[0, :] = np.sqrt(1.0 / BLOCK_SIZE)
        _D = mat.astype(np.float32)
    return _D


def basis_flat(positions: list[tuple[int, int]]) -> np.ndarray:
    """把若干 (u,v) 频点展开为像素域基向量，形状 (len(positions), 64)。

    由于 D 正交，单个系数的逆变换就是 c * (D[u] ⊗ D[v])，
    因此嵌入时只需对少量系数求逆，无需整块 IDCT，速度很快。
    """
    d = dct_matrix()
    return np.stack([np.outer(d[u], d[v]).reshape(-1) for (u, v) in positions]).astype(
        np.float32
    )


def block_view(channel: np.ndarray, oy: int, ox: int):
    """按 (oy, ox) 起点切分为 8x8 块。

    返回 (blocks, ny, nx)，blocks 形状 (ny*nx, 8, 8)，按行优先排列；
    不足一个块的边缘会被裁掉。
    """
    h, w = channel.shape[:2]
    ny = (h - oy) // BLOCK_SIZE
    nx = (w - ox) // BLOCK_SIZE
    if ny <= 0 or nx <= 0:
        return None, 0, 0
    region = channel[oy : oy + ny * BLOCK_SIZE, ox : ox + nx * BLOCK_SIZE]
    blocks = (
        region.reshape(ny, BLOCK_SIZE, nx, BLOCK_SIZE)
        .transpose(0, 2, 1, 3)
        .reshape(ny * nx, BLOCK_SIZE, BLOCK_SIZE)
    )
    return blocks, ny, nx


def blocks_to_channel(blocks: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """block_view 的逆操作：把 (ny*nx,8,8) 还原为二维图像。"""
    return (
        blocks.reshape(ny, nx, BLOCK_SIZE, BLOCK_SIZE)
        .transpose(0, 2, 1, 3)
        .reshape(ny * BLOCK_SIZE, nx * BLOCK_SIZE)
    )


def unit_positions() -> list[tuple[int, int]]:
    from .config import COEFF_PAIRS

    positions: list[tuple[int, int]] = []
    for u1, v1, u2, v2 in COEFF_PAIRS:
        positions.append((u1, v1))
        positions.append((u2, v2))
    return positions
