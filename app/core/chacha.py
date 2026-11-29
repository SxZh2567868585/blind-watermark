"""ChaCha20 流加密（RFC 8439），纯 Python 实现，无第三方依赖。

用途：对水印载荷正文做密钥加密（keystream XOR）。
- 密钥来自 PBKDF2 派生的种子（见 crypto.py）；
- nonce 为 8 字节，由 encoder.py 按「密钥种子 + 载荷内容」确定性派生，
  明文存于载荷头部，补零扩展为 RFC 8439 的 12 字节 nonce；
  不同内容的 nonce 必然不同，避免同密钥多图之间的「两字板」问题。
正确性由 tests/test_chacha.py 按 RFC 8439 §2.3.2 / §2.4.2 的官方测试向量验证。
"""

from __future__ import annotations

import struct

_MASK32 = 0xFFFFFFFF

# "expand 32-byte k" 的四个 32 位字（小端）
_CONSTANTS = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)


def _rotl(v: int, n: int) -> int:
    return ((v << n) | (v >> (32 - n))) & _MASK32


def _quarter_round(s: list[int], a: int, b: int, c: int, d: int) -> None:
    s[a] = (s[a] + s[b]) & _MASK32
    s[d] = _rotl(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & _MASK32
    s[b] = _rotl(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b]) & _MASK32
    s[d] = _rotl(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & _MASK32
    s[b] = _rotl(s[b] ^ s[c], 7)


def _rounds(state: list[int]) -> list[int]:
    working = list(state)
    for _ in range(10):                     # 20 轮 = 10 个双轮
        # 列
        _quarter_round(working, 0, 4, 8, 12)
        _quarter_round(working, 1, 5, 9, 13)
        _quarter_round(working, 2, 6, 10, 14)
        _quarter_round(working, 3, 7, 11, 15)
        # 对角
        _quarter_round(working, 0, 5, 10, 15)
        _quarter_round(working, 1, 6, 11, 12)
        _quarter_round(working, 2, 7, 8, 13)
        _quarter_round(working, 3, 4, 9, 14)
    return [(working[i] + state[i]) & _MASK32 for i in range(16)]


def _words(data: bytes) -> tuple[int, ...]:
    return struct.unpack("<" + "I" * (len(data) // 4), data)


def chacha20_block(key: bytes, nonce12: bytes, counter: int) -> bytes:
    """生成一个 64 字节 keystream 块。key 32 字节，nonce12 12 字节，counter 32 位。"""
    if len(key) != 32 or len(nonce12) != 12:
        raise ValueError("ChaCha20 参数长度错误")
    state = list(_CONSTANTS)
    state += list(_words(key))
    state.append(counter & _MASK32)
    state += list(_words(nonce12))
    out = _rounds(state)
    return struct.pack("<16I", *out)


def chacha20_xor(key: bytes, nonce8: bytes, data: bytes, initial_counter: int = 1) -> bytes:
    """对 data 做 keystream XOR（加密与解密同一函数）。

    nonce8 为 8 字节随机数，按 RFC 8439 扩展为 12 字节 nonce：前 4 字节补零。
    """
    if len(nonce8) != 8:
        raise ValueError("nonce 必须为 8 字节")
    nonce12 = b"\x00\x00\x00\x00" + nonce8
    out = bytearray(len(data))
    counter = initial_counter
    for offset in range(0, len(data), 64):
        ks = chacha20_block(key, nonce12, counter)
        counter += 1
        chunk = data[offset : offset + 64]
        out[offset : offset + len(chunk)] = bytes(a ^ b for a, b in zip(chunk, ks))
    return bytes(out)
