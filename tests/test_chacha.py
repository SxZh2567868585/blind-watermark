"""ChaCha20 正确性测试：按 RFC 8439 §2.3.2 / §2.4.2 官方测试向量逐字节比对。

用法：python tests/test_chacha.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.core.chacha import chacha20_block, chacha20_xor  # noqa: E402

KEY = bytes(range(32))
NONCE_BLOCK = bytes.fromhex("000000090000004a00000000")
NONCE_ENC = bytes.fromhex("000000000000004a00000000")
EXPECTED_BLOCK = bytes.fromhex(
    "10f1e7e4d13b5915500fdd1fa32071c4"
    "c7d1f4c733c068030422aa9ac3d46c4e"
    "d2826446079faa0914c2d705d98b02a2"
    "b5129cd1de164eb9cbd083e8a2503c4e"
)
PLAINTEXT = (
    b"Ladies and Gentlemen of the class of '99: If I could offer you "
    b"only one tip for the future, sunscreen would be it."
)
EXPECTED_CIPHERTEXT = bytes.fromhex(
    "6e2e359a2568f98041ba0728dd0d6981"
    "e97e7aec1d4360c20a27afccfd9fae0b"
    "f91b65c5524733ab8f593dabcd62b357"
    "1639d624e65152ab8f530c359f0861d8"
    "07ca0dbf500d6a6156a38e088a22b65e"
    "52bc514d16ccf806818ce91ab7793736"
    "5af90bbf74a35be6b40b8eedf2785e42"
    "874d"
)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("  [通过]", msg)


def main() -> int:
    print("== ChaCha20（RFC 8439 测试向量）==")
    block = chacha20_block(KEY, NONCE_BLOCK, counter=1)
    check(block == EXPECTED_BLOCK, "§2.3.2 单块函数输出与 RFC 一致（64 字节逐字节相同）")

    ct = chacha20_xor(KEY, NONCE_ENC[4:], PLAINTEXT, initial_counter=1)
    check(ct == EXPECTED_CIPHERTEXT, "§2.4.2 加密输出与 RFC 一致（114 字节逐字节相同）")

    pt = chacha20_xor(KEY, NONCE_ENC[4:], ct, initial_counter=1)
    check(pt == PLAINTEXT, "自解密还原明文")

    # 不同 nonce / 计数器的密钥流必须不同
    ks_a = chacha20_xor(KEY, b"12345678", b"\x00" * 200)
    ks_b = chacha20_xor(KEY, b"12345679", b"\x00" * 200)
    ks_c = chacha20_xor(KEY, b"12345678", b"\x00" * 200, initial_counter=2)
    check(ks_a != ks_b and ks_a != ks_c, "不同 nonce / 计数器产生不同密钥流")

    # 长度跨块边界（> 64 字节）分块正确：续段须从对应计数器继续
    data = bytes(range(200))
    whole = chacha20_xor(KEY, b"abcdefgh", data)
    split = chacha20_xor(KEY, b"abcdefgh", data[:64]) + chacha20_xor(
        KEY, b"abcdefgh", data[64:], initial_counter=2
    )
    check(whole == split, "分块 keystream 与整段一致（续段计数器正确）")
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
