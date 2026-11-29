"""载荷编码：字段 → JSON → zlib → ChaCha20 → RS 纠错码 → 比特流；以及反向解码。

比特流与容器结构
----------------

    比特流（2016 bit，嵌入到全图槽位，槽位映射见 slot_indices）：
    ┌──────────────┬──────────────────────────────────────────────┐
    │ SYNC 96 bit  │  RS(240,210) 系统码码字 1920 bit              │
    │ 固定同步图样  │  [MAGIC 16B][确定性 nonce 8B][ChaCha20 密文   │
    │ （不加密）    │   ≤186B][零填充至 210B]                       │
    └──────────────┴──────────────────────────────────────────────┘

    密文 = ChaCha20(key, nonce, zlib(JSON))；JSON 字段：
    {"ts": 时间, "note": 备注, "kv": {键: 值}, "v": 工具版本, "kid": 密钥指纹}

同步图样（SYNC）不参与加密与扩频调制：提取端无需密钥即可完成「循环移位定位」，
从而在密钥错误时也能把失败原因定位为「校验失败」而不是「未检测到水印」；
载荷内容本身仍由密钥扩频解调 + ChaCha20 解密双重保护。

任何一层不匹配（同步得分过低 / RS 不可纠 / 魔数不符 / 解密解压失败 / 指纹不符）
都会被判定为提取失败，不会向用户展示错误的明文。
"""

from __future__ import annotations

import hashlib
import json
import re
import zlib
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from . import ecc
from .chacha import chacha20_xor
from .config import (
    MAGIC,
    MAGIC_SIZE,
    MAX_CIPHER_BYTES,
    NONCE_SIZE,
    PAIRS_PER_BLOCK,
    RS_K,
    RS_N,
    RS_PARITY,
    SLOT_PERIOD,
    SYNC_BITS,
    TILE_MX,
    TILE_MY,
    TOOL_VERSION,
    TOTAL_BITS,
)
from .crypto import chacha_key, derive_seed, key_fingerprint

MAX_EXTRAS = 8                 # 自定义键值对数量上限
MAX_KV_LEN = 40                # 单个键/值长度上限
MAX_NOTE_CHARS = 400           # 备注长度上限（超出会被 JSON 压缩预算拒绝）
TS_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


class WatermarkError(Exception):
    """可读的业务错误（直接展示给用户）。"""


@dataclass
class WatermarkPayload:
    timestamp: str
    note: str = ""
    extras: dict[str, str] = field(default_factory=dict)
    key_id: str = ""
    tool_version: str = TOOL_VERSION

    def as_dict(self) -> dict:
        return {
            "ts": self.timestamp,
            "note": self.note,
            "kv": {str(k)[:MAX_KV_LEN]: str(v)[:MAX_KV_LEN] for k, v in self.extras.items()},
            "v": self.tool_version,
            "kid": self.key_id,
        }


def now_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def validate_payload(payload: WatermarkPayload) -> None:
    """嵌入前的字段合法性检查（给出可读错误）。"""
    if not payload.timestamp:
        raise WatermarkError("时间日期不能为空")
    if len(payload.timestamp) > 32:
        raise WatermarkError("时间日期过长（应为 YYYY-MM-DD HH:MM:SS）")
    if len(payload.note) > MAX_NOTE_CHARS:
        raise WatermarkError(f"备注过长：{len(payload.note)} 字符，上限 {MAX_NOTE_CHARS}。")
    if len(payload.extras) > MAX_EXTRAS:
        raise WatermarkError(f"自定义字段过多：最多 {MAX_EXTRAS} 组。")


# ---------------------------------------------------------------------------
# 同步图样：m-序列（本原多项式 x^6 + x + 1），平衡、自相关尖锐，代码内生成
# ---------------------------------------------------------------------------
def _make_sync_bytes() -> bytes:
    state = 0b111111
    bits: list[int] = []
    for _ in range(SYNC_BITS):
        bits.append(state & 1)
        fb = ((state >> 1) ^ state) & 1        # x^6 + x + 1
        state = (state >> 1) | (fb << 5)
    return np.packbits(np.array(bits, dtype=np.uint8)).tobytes()


SYNC_BYTES: bytes = _make_sync_bytes()
# 注意先转 float 再做 ±1 映射，避免 uint8 回绕（0-1 会变成 255）
SYNC_POLARITY: np.ndarray = (
    np.unpackbits(np.frombuffer(SYNC_BYTES, dtype=np.uint8)).astype(np.float32) * 2.0 - 1.0
)


# ---------------------------------------------------------------------------
# 编码：字段 → 比特流
# ---------------------------------------------------------------------------
def encode_framed(payload: WatermarkPayload, seed: bytes) -> tuple[bytes, bytes]:
    """字段 → [MAGIC|nonce|密文] 帧。返回 (framed RS_K 字节, nonce 8 字节)。

    nonce 由「密钥种子 + 压缩后载荷」确定性派生：同一密钥与同一内容必然得到
    同一 nonce（嵌入结果可复现），不同内容的 nonce 必然不同（不构成两字板重放）。
    """
    data = payload.as_dict()
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    blob = zlib.compress(raw, 9)
    if len(blob) > MAX_CIPHER_BYTES:
        raise WatermarkError(
            f"水印信息过长：压缩后 {len(blob)} 字节，超出上限 {MAX_CIPHER_BYTES} 字节。"
            "请精简备注或自定义字段。"
        )
    nonce = hashlib.sha256(b"blind-wm/v2/nonce/" + seed + b"/" + blob).digest()[:NONCE_SIZE]
    ct = chacha20_xor(chacha_key(seed), nonce, blob, initial_counter=1)
    framed = MAGIC + nonce + ct
    framed += b"\x00" * (RS_K - len(framed))
    return framed, nonce


def encode_bits(payload: WatermarkPayload, seed: bytes) -> np.ndarray:
    """字段 → TOTAL_BITS 长度的比特流（含同步图样与 RS 码字）。"""
    framed, _ = encode_framed(payload, seed)
    codeword = ecc.rs_encode(np.frombuffer(framed, dtype=np.uint8), RS_PARITY)
    assert codeword.size == RS_N
    stream = SYNC_BYTES + codeword.tobytes()
    return np.unpackbits(np.frombuffer(stream, dtype=np.uint8))


def slot_polarities(bits: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """比特流 → 各槽位的目标差值符号（±1，形状 (SLOT_PERIOD,)）。

    同步区（前 SYNC_BITS 个比特）不乘密钥符号；信息区乘上密钥扩频符号。
    未使用的槽位为 0（不承载信息，嵌入时保持原样）。
    """
    pol = np.zeros(SLOT_PERIOD, dtype=np.float32)
    bipolar = bits.astype(np.float32) * 2.0 - 1.0
    pol[:SYNC_BITS] = bipolar[:SYNC_BITS]
    pol[SYNC_BITS:TOTAL_BITS] = bipolar[SYNC_BITS:] * signs[SYNC_BITS:TOTAL_BITS].astype(np.float32)
    return pol


def slot_indices(ny: int, nx: int) -> np.ndarray:
    """每个 8x8 块、每个系数对对应的槽位编号，形状 (ny*nx, PAIRS_PER_BLOCK)。

    slot = ((by * TILE_MX + bx) * PAIRS + p) mod SLOT_PERIOD
    槽位 < TOTAL_BITS 的才承载信息（嵌入与提取两侧使用同一映射）。
    """
    by, bx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    base = by.ravel() * TILE_MX + bx.ravel()
    slot = (base[:, None] * PAIRS_PER_BLOCK + np.arange(PAIRS_PER_BLOCK)[None, :]) % SLOT_PERIOD
    return slot.astype(np.int32)


def distinct_slots(nx: int, ny: int) -> int:
    """一张 nx×ny 块的图可用的「互不相同」槽位数（决定最小图片尺寸）。"""
    return min(nx, TILE_MX) * min(ny, TILE_MY) * PAIRS_PER_BLOCK


# ---------------------------------------------------------------------------
# 解码：码字 → 字段
# ---------------------------------------------------------------------------
def decode_framed(codeword_bytes: bytes, seed: bytes, expect_fingerprint: str) -> dict:
    """[MAGIC|nonce|密文] → 字段 dict。任何一步失败抛 WatermarkError。"""
    framed = codeword_bytes[:RS_K]
    if framed[:MAGIC_SIZE] != MAGIC:
        raise WatermarkError("魔数不匹配")
    nonce = framed[MAGIC_SIZE : MAGIC_SIZE + NONCE_SIZE]
    ct = framed[MAGIC_SIZE + NONCE_SIZE :]
    blob = chacha20_xor(chacha_key(seed), nonce, ct, initial_counter=1)
    try:
        raw = zlib.decompress(blob)
    except zlib.error as exc:
        raise WatermarkError("解压失败（密钥错误或数据损坏）") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WatermarkError("载荷解析失败") from exc
    if not isinstance(data, dict):
        raise WatermarkError("载荷格式错误")
    kid = str(data.get("kid", ""))
    if expect_fingerprint and kid != expect_fingerprint:
        raise WatermarkError("密钥指纹不符")
    # 字段规整与基本校验
    ts = str(data.get("ts", ""))[:32]
    if not TS_PATTERN.match(ts):
        raise WatermarkError("时间日期字段异常")
    note = str(data.get("note", ""))[:MAX_NOTE_CHARS]
    kv_raw = data.get("kv")
    kv: dict[str, str] = {}
    if isinstance(kv_raw, dict):
        for k, v in list(kv_raw.items())[:MAX_EXTRAS]:
            kv[str(k)[:MAX_KV_LEN]] = str(v)[:MAX_KV_LEN]
    version = str(data.get("v", ""))[:16]
    return {"timestamp": ts, "note": note, "extras": kv, "key_id": kid, "tool_version": version}
