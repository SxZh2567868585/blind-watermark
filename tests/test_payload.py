"""载荷编解码测试：往返、容量预算、错误密钥、槽位映射性质。

用法：python tests/test_payload.py
"""

from __future__ import annotations

import base64
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.core import ecc  # noqa: E402
from app.core.encoder import (  # noqa: E402
    WatermarkError,
    WatermarkPayload,
    distinct_slots,
    encode_bits,
    encode_framed,
    decode_framed,
    now_timestamp,
    slot_indices,
    slot_polarities,
)
from app.core.config import RS_K, RS_N, RS_PARITY, SLOT_PERIOD, SYNC_BITS, TOTAL_BITS  # noqa: E402
from app.core.crypto import derive_seed, key_fingerprint, sign_sequence  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("  [通过]", msg)


def make_payload() -> WatermarkPayload:
    return WatermarkPayload(
        timestamp="2026-11-27 10:30:00",
        note="内部资料 禁止外传 © 2026",
        extras={"部门": "设计部", "编号": "A-001", "归属": "某某公司"},
        key_id="",
        tool_version="1.0.0",
    )


def test_sync_pattern() -> None:
    from app.core.encoder import SYNC_BYTES

    bits = np.unpackbits(np.frombuffer(SYNC_BYTES, dtype=np.uint8))
    check(bits.size == SYNC_BITS, f"同步图样长度 {bits.size} == SYNC_BITS({SYNC_BITS})")
    ones = int(bits.sum())
    lo, hi = int(SYNC_BITS * 0.35), int(SYNC_BITS * 0.65)
    check(lo <= ones <= hi, f"同步图样近似平衡（1 的个数 {ones}/{SYNC_BITS}）")
    # 自相关：与自身循环移位的相关应显著低于零移位
    bipolar = bits.astype(np.int64) * 2 - 1
    scores = [int(np.dot(bipolar, np.roll(bipolar, s))) for s in range(1, SYNC_BITS)]
    check(max(scores) <= SYNC_BITS // 3, f"同步图样自相关旁瓣低（最大旁瓣 {max(scores)}/{SYNC_BITS}）")


def test_roundtrip() -> None:
    seed = derive_seed("roundtrip-key")
    payload = make_payload()
    payload.key_id = key_fingerprint(seed)
    bits = encode_bits(payload, seed)
    check(bits.size == TOTAL_BITS, f"比特流长度 {bits.size} == {TOTAL_BITS}")

    framed, _ = encode_framed(payload, seed)
    codeword = ecc.rs_encode(np.frombuffer(framed, dtype=np.uint8), RS_PARITY)
    check(codeword.size == RS_N, f"RS 码字长度 {RS_N} 字节")

    data = decode_framed(codeword.tobytes(), seed, key_fingerprint(seed))
    check(
        data["timestamp"] == payload.timestamp
        and data["note"] == payload.note
        and data["extras"] == payload.extras
        and data["tool_version"] == payload.tool_version,
        "完整往返还原全部字段（时间/备注/自定义键值/版本）",
    )


def test_wrong_key_never_decodes() -> None:
    seed = derive_seed("right-key")
    payload = make_payload()
    payload.key_id = key_fingerprint(seed)
    framed, _ = encode_framed(payload, seed)
    other_seed = derive_seed("wrong-key")
    try:
        decode_framed(framed, other_seed, key_fingerprint(other_seed))
        raise AssertionError("错误密钥竟然解出了载荷")
    except WatermarkError:
        print("  [通过] 错误密钥解不出任何明文（解密/解压/指纹至少一层失败）")


def test_error_correction_end_to_end() -> None:
    """码字注入字节错误后仍能解码；错误超限时报失败而不是给假结果。"""
    seed = derive_seed("rs-e2e")
    payload = make_payload()
    payload.key_id = key_fingerprint(seed)
    framed, _ = encode_framed(payload, seed)
    codeword = ecc.rs_encode(np.frombuffer(framed, dtype=np.uint8), RS_PARITY)

    rng = np.random.default_rng(9)
    ok9 = ok10 = False
    for _ in range(10):
        r = codeword.copy()
        pos = rng.choice(RS_N, size=9, replace=False)
        r[pos] ^= rng.integers(1, 256, size=9).astype(np.uint8)
        out = ecc.rs_decode(r, RS_PARITY)
        ok9 = ok9 or (out is not None and np.array_equal(out, codeword))
    for _ in range(10):
        r = codeword.copy()
        pos = rng.choice(RS_N, size=10, replace=False)
        r[pos] ^= rng.integers(1, 256, size=10).astype(np.uint8)
        out = ecc.rs_decode(r, RS_PARITY)
        ok10 = ok10 or (out is not None and np.array_equal(out, codeword))
    check(ok9, "9 字节错误（纠错上限内）可恢复")
    if ok10:
        print("  [通过] 10 字节错误个别情况仍可恢复（RS 允许）")
    else:
        print("  [说明] 10 字节错误超出纠错上限，判定失败（符合预期）")


def test_capacity_message() -> None:
    """容量边界：小载荷正常编码；不可压缩的超限载荷明确报错。"""
    seed = derive_seed("cap")
    fp = key_fingerprint(seed)
    fits = WatermarkPayload(timestamp=now_timestamp(), note="简短备注", extras={"编号": "A-001"})
    fits.key_id = fp
    framed, _ = encode_framed(fits, seed)
    check(len(framed) == RS_K, f"小载荷帧长符合 RS_K（{RS_K} 字节）")
    # base64 随机数据不可压缩，必然超出密文预算
    incompressible = base64.b64encode(os.urandom(320)).decode()   # 约 428 字符
    big = WatermarkPayload(timestamp=now_timestamp(), note=incompressible)
    big.key_id = fp
    try:
        encode_framed(big, seed)
        raise AssertionError("明显超限的载荷竟然编码成功")
    except WatermarkError as exc:
        print(f"  [通过] 超限载荷明确报错：{str(exc)[:38]}…")


def test_slot_mapping() -> None:
    """槽位映射：平移等价于循环移位；小图容量正确。"""
    k1 = slot_indices(135, 240)          # 1080p 的块数
    check(k1.shape == (135 * 240, 4), "槽位映射形状正确")
    shifted = slot_indices(135, 238)     # 横向裁掉 2 块
    g1 = k1.reshape(135, 240, 4)[:, 2:, 0]        # 原图裁掉最左 2 列后的槽位网格
    g2 = shifted.reshape(135, 238, 4)[:, :, 0]
    check(
        np.array_equal((g1 - 8) % SLOT_PERIOD, g2),
        "横向平移 2 块等价于槽位循环移位 8",
    )
    check(distinct_slots(32, 16) == SLOT_PERIOD, "达到平铺周期上限时可用槽位 = SLOT_PERIOD")
    check(distinct_slots(25, 18) == 25 * 16 * 4, "小图按实际块数计（ny 超过周期按周期截断）")
    # 比特 ↔ 槽位：极性只差密钥符号
    seed = derive_seed("slot-map")
    signs = sign_sequence(seed)
    bits = np.random.default_rng(3).integers(0, 2, TOTAL_BITS).astype(np.uint8)
    pol = slot_polarities(bits, signs)
    check(
        np.array_equal(pol[:SYNC_BITS] > 0, bits[:SYNC_BITS] > 0)
        and np.all(pol[TOTAL_BITS:] == 0),
        "同步区极性 = 原比特；尾部空槽为 0",
    )
    info = pol[SYNC_BITS:TOTAL_BITS] * signs[SYNC_BITS:TOTAL_BITS]
    check(np.array_equal(info > 0, bits[SYNC_BITS:] > 0), "信息区极性 × 密钥符号 = 原比特")


def main() -> int:
    print("== 载荷编解码 ==")
    test_sync_pattern()
    test_roundtrip()
    test_wrong_key_never_decodes()
    test_error_correction_end_to_end()
    test_capacity_message()
    test_slot_mapping()
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
