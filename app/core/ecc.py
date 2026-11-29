"""Reed-Solomon 纠错编解码（GF(256)，纯 NumPy 实现，无第三方依赖）。

约定
----
* 有限域 GF(2^8)，本原多项式 0x11D（x^8 + x^4 + x^3 + x^2 + 1），生成元 α = 2。
* 使用「缩短 RS(255 → n)」系统码：码字 = [信息 k 字节][校验 nsym 字节]，
  多项式 c(x) = Σ c_i · x^(n-1-i)。
* 生成多项式 g(x) = Π_{j=0}^{nsym-1} (x - α^j)，即校验根为 α^0 … α^(nsym-1)（b = 0）。
* 可纠正 e 个「未知位置错误」+ s 个「已知位置擦除」，条件 2e + s ≤ nsym。
  提取端的擦除位置来自软判决可靠度（越不可靠的字节越先被标记为擦除），
  因此同等冗余下比纯纠错多出一倍的容错空间。

所有多项式都用「低次在前」的系数数组表示：p[i] 是 x^i 的系数。
"""

from __future__ import annotations

import numpy as np

PRIM_POLY = 0x11D
FIELD_SIZE = 255


# ---------------------------------------------------------------------------
# 有限域查表
# ---------------------------------------------------------------------------
def _build_exp_log() -> tuple[list[int], list[int]]:
    exp = [0] * 512
    log = [0] * 256
    x = 1
    for i in range(FIELD_SIZE):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= PRIM_POLY
    for i in range(FIELD_SIZE, 512):
        exp[i] = exp[i - FIELD_SIZE]
    return exp, log


_EXP_LIST, _LOG_LIST = _build_exp_log()
EXP = np.array(_EXP_LIST, dtype=np.int32)       # 长度 512：索引相加无需取模
LOG = np.array(_LOG_LIST, dtype=np.int32)       # LOG[0] 无意义，使用前需判零


def _build_mul_table() -> np.ndarray:
    a = np.arange(256, dtype=np.int32)[:, None]
    b = np.arange(256, dtype=np.int32)[None, :]
    zero = (a == 0) | (b == 0)
    return np.where(zero, 0, EXP[LOG[a] + LOG[b]]).astype(np.uint8)


MUL = _build_mul_table()                        # 256×256 乘法表，MUL[a, b] = a·b


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP_LIST[_LOG_LIST[a] + _LOG_LIST[b]]


def gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("GF(256) 除零")
    if a == 0:
        return 0
    return _EXP_LIST[(_LOG_LIST[a] - _LOG_LIST[b]) % FIELD_SIZE]


def gf_pow(a: int, n: int) -> int:
    if n == 0:
        return 1
    if a == 0:
        return 0
    return _EXP_LIST[(_LOG_LIST[a] * n) % FIELD_SIZE]


def gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("GF(256) 零没有逆元")
    return _EXP_LIST[FIELD_SIZE - _LOG_LIST[a]]


# ---------------------------------------------------------------------------
# 多项式工具（低次在前）
# ---------------------------------------------------------------------------
def poly_trim(p: np.ndarray) -> np.ndarray:
    """去掉高次的零系数（至少保留常数项）。"""
    p = np.asarray(p, dtype=np.uint8)
    nz = np.flatnonzero(p)
    return p[: nz[-1] + 1] if nz.size else p[:1]


def poly_mul(a: np.ndarray, b: np.ndarray, out_len: int | None = None) -> np.ndarray:
    """GF(256) 多项式乘法；out_len 不为 None 时只保留低于 x^out_len 的部分。"""
    a = np.asarray(a, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8)
    total = a.size + b.size - 1
    size = total if out_len is None else min(out_len, total)
    out = np.zeros(size, dtype=np.uint8)
    for i in range(min(a.size, size)):
        seg = MUL[a[i], b[: size - i]]
        out[i : i + seg.size] ^= seg
    return out


def poly_eval(p: np.ndarray, x: np.ndarray | int) -> np.ndarray:
    """秦九韶求值：x 可以是标量或数组，返回 p(x)。"""
    p = np.asarray(p, dtype=np.uint8)
    x_arr = np.asarray(x, dtype=np.uint8)
    result = np.zeros_like(x_arr, dtype=np.uint8)
    for coef in p[::-1]:
        result = MUL[result.ravel(), x_arr.ravel()].reshape(result.shape) ^ coef
    return result


_GEN_CACHE: dict[int, np.ndarray] = {}


def generator_poly(nsym: int) -> np.ndarray:
    """g(x) = Π_{j=0}^{nsym-1} (x - α^j)，结果带缓存。"""
    gen = _GEN_CACHE.get(nsym)
    if gen is None:
        gen = np.array([1], dtype=np.uint8)
        for j in range(nsym):
            root = gf_pow(2, j)
            # (x - α^j) 在特征 2 下即 (x + α^j) → 低次在前：[α^j, 1]
            gen = poly_mul(gen, np.array([root, 1], dtype=np.uint8))
        gen = np.asarray(gen, dtype=np.uint8)
        _GEN_CACHE[nsym] = gen
    return gen


# ---------------------------------------------------------------------------
# 编码
# ---------------------------------------------------------------------------
def rs_encode(message: np.ndarray, nsym: int) -> np.ndarray:
    """系统码编码：返回码字 [message | parity]（长度 k + nsym）。"""
    msg = np.asarray(message, dtype=np.uint8)
    k = msg.size
    gen = generator_poly(nsym)
    work = np.zeros(k + nsym, dtype=np.uint8)
    work[:k] = msg
    # 多项式长除法：work mod g(x)，余数即校验位
    # work 是「高次在前」布局，因此生成多项式也要翻转成高次在前
    table = MUL[:, gen[::-1]].astype(np.uint8)  # table[c] = c · g(x)（高次在前）
    for i in range(k):
        coef = int(work[i])
        if coef:
            work[i : i + nsym + 1] ^= table[coef]
    return np.concatenate([msg, work[k:]])


# ---------------------------------------------------------------------------
# 校验子
# ---------------------------------------------------------------------------
_MULT_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _multipliers(n: int, nsym: int) -> np.ndarray:
    """mult[j, i] = α^{j·(n-1-i) mod 255}，用于一次算出全部校验子。"""
    key = (n, nsym)
    m = _MULT_CACHE.get(key)
    if m is None:
        j = np.arange(nsym, dtype=np.int64)[:, None]
        i = np.arange(n, dtype=np.int64)[None, :]
        e = (j * (n - 1 - i)) % FIELD_SIZE
        m = EXP[e].astype(np.uint8)
        _MULT_CACHE[key] = m
    return m


def syndromes(word: np.ndarray, nsym: int) -> np.ndarray:
    """S_j = r(α^j)，j = 0..nsym-1。全零表示（在码的检测能力内）无错误。"""
    r = np.asarray(word, dtype=np.uint8)
    mult = _multipliers(r.size, min(nsym, r.size))
    log_r = np.where(r == 0, 0, LOG[r])          # (n,)
    prod = np.where(r[None, :] == 0, 0, EXP[log_r[None, :] + LOG[mult]])
    return np.bitwise_xor.reduce(prod.astype(np.uint8), axis=1)[:nsym]


# ---------------------------------------------------------------------------
# 解码
# ---------------------------------------------------------------------------
def berlekamp_massey(synd: np.ndarray) -> np.ndarray:
    """BM 算法：由校验子序列求错误定位多项式 Λ(x)（低次在前）。

    标准形式（Wikiversity / reedsolo 同款）：
        d = S[n] ^ Σ_{i=1..L} C[i]·S[n-i]
        若 d≠0：C += (d/b_scalar)·x^m·B(x)
        若 2L ≤ n：B ← 旧 C；L ← n+1-L；b_scalar ← d；m ← 1；否则 m ← m+1
    """
    s = np.asarray(synd, dtype=np.uint8)
    nsym = s.size
    c = np.zeros(nsym + 1, dtype=np.uint8)
    c[0] = 1                                     # C(x)
    b = c.copy()                                 # B(x)，上一次 L 更新前的 C
    length, shift, last = 0, 1, 1                # L、m、b_scalar
    for n in range(nsym):
        if length:
            # idx = n-1 … n-L（≥ 0：拟合前 n 个符号的最小多项式次数 ≤ n）
            idx = np.maximum(n - np.arange(1, length + 1), 0)
            disc = int(s[n]) ^ int(
                np.bitwise_xor.reduce(MUL[c[1 : length + 1], s[idx]])
            )
        else:
            disc = int(s[n])
        if disc == 0:
            shift += 1
            continue
        coef = gf_div(disc, last)
        old = c.copy()
        c[shift:] ^= MUL[coef, b[: c.size - shift]]      # C += coef·x^m·B
        if 2 * length <= n:
            b = old
            length, last, shift = n + 1 - length, disc, 1
        else:
            shift += 1
    return poly_trim(c[: length + 1])


def find_roots(locator: np.ndarray, n: int) -> np.ndarray | None:
    """Chien 搜索。返回出错位置（升序）；根的数量与多项式次数不符时返回 None。"""
    deg = locator.size - 1
    if deg == 0:
        return np.zeros(0, dtype=np.int64)
    if deg > n:
        return None
    e = np.arange(n, dtype=np.int64)
    inv_exp = (FIELD_SIZE - ((n - 1 - e) % FIELD_SIZE)) % FIELD_SIZE   # X_i^{-1} 的指数
    x_inv = EXP[inv_exp].astype(np.uint8)
    val = poly_eval(locator, x_inv)
    positions = e[val == 0]
    return positions if positions.size == deg else None


def _error_values(
    synd: np.ndarray, locator: np.ndarray, positions: np.ndarray, n: int
) -> np.ndarray | None:
    """Forney 算法（b = 0）：e_l = X_l · Ω(X_l^{-1}) / Ψ'(X_l^{-1})。"""
    nsym = synd.size
    omega = poly_mul(np.asarray(synd, dtype=np.uint8), locator, out_len=nsym)
    exp = (n - 1 - positions) % FIELD_SIZE
    x = EXP[exp].astype(np.uint8)
    x_inv = EXP[(FIELD_SIZE - exp) % FIELD_SIZE].astype(np.uint8)
    derivative = locator.copy()
    derivative[0::2] = 0                       # 特征 2 下只有奇次项保留
    num = poly_eval(omega, x_inv).astype(np.int64)
    den = poly_eval(derivative[1:], x_inv).astype(np.int64)   # Ψ'(x) = Σ c_{2k+1} x^k
    if np.any(den == 0) or np.any(num == 0):
        return None
    log_x = LOG[x.astype(np.int64)]
    ratio = EXP[(LOG[num] - LOG[den]) % FIELD_SIZE]
    return EXP[log_x + LOG[ratio]].astype(np.uint8)


def rs_decode(word: np.ndarray, nsym: int, erase_pos=None) -> np.ndarray | None:
    """错误-擦除联合译码。

    word     : 收到的码字 [信息 | 校验]，长度 k + nsym。
    erase_pos: 已知不可靠的位置下标（相对于 word）。
    返回纠正后的码字；超出纠错能力（或结果自检不通过）时返回 None。
    """
    r = np.asarray(word, dtype=np.uint8)
    n = r.size
    if n > FIELD_SIZE:
        raise ValueError("缩短码长度不能超过 255")
    erasures = (
        np.zeros(0, dtype=np.int64)
        if erase_pos is None or len(erase_pos) == 0
        else np.unique(np.asarray(erase_pos, dtype=np.int64))
    )
    erasures = erasures[(erasures >= 0) & (erasures < n)]
    if erasures.size > nsym:      # 容量条件 2e + s ≤ nsym：s 最多等于 nsym
        return None

    synd = syndromes(r, nsym)
    if not synd.any():
        return r.copy()

    # 1) 擦除定位多项式 Γ(x) = Π (1 - X_j x)，X_j = α^(n-1-pos)
    #    根在 X_j^{-1}，与 BM 定位多项式的根约定一致
    gamma = np.array([1], dtype=np.uint8)
    for pos in erasures:
        x_j = gf_pow(2, n - 1 - int(pos))
        grown = np.zeros(gamma.size + 1, dtype=np.uint8)
        grown[: gamma.size] = gamma                  # Γ
        grown[1:] ^= MUL[x_j, gamma]                 # + X_j · x · Γ
        gamma = grown

    # 2) Forney 校验子：T = (S·Γ) mod x^nsym，去掉前 ν 项后仅含「未知位置错误」
    if erasures.size:
        forney = poly_mul(synd, gamma, out_len=nsym)[erasures.size:]
    else:
        forney = synd

    # 3) BM + Chien
    err_loc = berlekamp_massey(forney)
    err_deg = err_loc.size - 1
    if err_deg * 2 + erasures.size > nsym:
        return None
    locator = poly_mul(err_loc, gamma) if erasures.size else err_loc
    positions = find_roots(locator, n)
    if positions is None:
        return None

    # 4) Forney 求错误值并修正
    values = _error_values(synd, locator, positions, n)
    if values is None:
        return None
    out = r.copy()
    out[positions] ^= values
    if syndromes(out, nsym).any():
        return None
    return out
