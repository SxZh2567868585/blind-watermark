"""密钥派生与扩频调制。

设计要点：
1. 密钥不写入图片。图片里只有「用密钥调制后的水印信号」与「密钥 8 位指纹」。
2. PBKDF2-HMAC-SHA256 从口令派生 32 字节种子（约 30ms，刻意放慢以抵抗暴力枚举），
   再从种子切出三路独立子密钥（域分隔）：
   - signs : PCG64 种子 → 逐槽位的扩频符号 s[j] ∈ {+1,-1}
   - chacha: ChaCha20 密钥（载荷正文加密）
   - fp    : 密钥指纹（仅用于界面展示「用的哪把密钥」，不可逆推）
3. 提取时必须使用同一密钥：符号序列不同则解调结果是噪声，无法通过
   RS 纠错、魔数与密钥指纹校验，也不会解出任何明文。
4. 派生结果按密钥字符串缓存（一次会话内多次嵌入/提取不重复做 PBKDF2）。
"""

from __future__ import annotations

import hashlib

import numpy as np

from .config import KEY_SALT, PBKDF2_ITERATIONS, SLOT_PERIOD

_sign_cache: dict[str, np.ndarray] = {}
_seed_cache: dict[str, bytes] = {}


def derive_seed(key: str) -> bytes:
    """PBKDF2-HMAC-SHA256（带缓存）：口令 → 32 字节种子。"""
    cached = _seed_cache.get(key)
    if cached is None:
        cached = hashlib.pbkdf2_hmac(
            "sha256", key.encode("utf-8"), KEY_SALT, PBKDF2_ITERATIONS, dklen=32
        )
        _seed_cache[key] = cached
    return cached


def _subkey(seed: bytes, domain: bytes) -> bytes:
    return hashlib.sha256(b"blind-wm/v2/" + domain + b"/" + seed).digest()


def chacha_key(seed: bytes) -> bytes:
    """载荷加密用的 ChaCha20 密钥（32 字节）。"""
    return _subkey(seed, b"chacha")


def key_fingerprint(seed: bytes) -> str:
    """密钥指纹：8 位十六进制，仅用于标识，不可反推密钥。"""
    return _subkey(seed, b"fp").hex()[:8]


def sign_sequence(seed: bytes, length: int = SLOT_PERIOD) -> np.ndarray:
    """扩频符号序列（±1），按种子缓存。

    由种子经 SHA-256 域分隔后驱动 PCG64 生成，与具体图像内容无关。
    """
    cached = _sign_cache.get(seed.hex())
    if cached is not None and cached.size >= length:
        return cached[:length]
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(_subkey(seed, b"signs"), "big")))
    bits = rng.integers(0, 2, size=length, dtype=np.uint8)
    signs = (bits.astype(np.int8) * 2 - 1).astype(np.int8)
    _sign_cache[seed.hex()] = signs
    return signs
