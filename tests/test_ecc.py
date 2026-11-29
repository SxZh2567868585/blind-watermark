"""Reed-Solomon 编解码单元测试（随机错误 / 擦除注入，穷举边界）。

用法：python tests/test_ecc.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.core import ecc  # noqa: E402

N = 240  # 本工具的缩短码长


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("  [通过]", msg)


def test_tables() -> None:
    # 乘法表与 log/exp 一致，且无零因子
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, 4000)
    b = rng.integers(0, 256, 4000)
    ref = np.array([ecc.gf_mul(int(x), int(y)) for x, y in zip(a, b)])
    check(np.array_equal(ref, ecc.MUL[a, b]), "MUL 表与 gf_mul 一致")
    inv_ok = all(ecc.gf_mul(v, ecc.gf_inv(v)) == 1 for v in range(1, 256))
    check(inv_ok, "所有非零元素存在逆元")
    # 本原性：α 的阶恰为 255
    orders = [k for k in range(1, 256) if ecc.gf_pow(2, k) == 1]
    check(orders == [255], "α=2 是本原元")


def test_generator_roots() -> None:
    ok = True
    for nsym in (2, 10, 60, 133):
        g = ecc.generator_poly(nsym)
        ok &= g.size == nsym + 1
        for j in range(nsym):
            ok &= int(ecc.poly_eval(g, ecc.gf_pow(2, j))) == 0
    check(ok, "生成多项式在全部校验根处取值为 0")


def test_encode_syndromes_zero() -> None:
    rng = np.random.default_rng(2)
    ok = True
    for _ in range(50):
        nsym = int(rng.integers(4, N - 8))
        k = N - nsym
        msg = rng.integers(0, 256, k).astype(np.uint8)
        cw = ecc.rs_encode(msg, nsym)
        ok &= cw.size == N and np.array_equal(cw[:k], msg)
        ok &= not ecc.syndromes(cw, nsym).any()
    check(ok, "随机信息编码后校验子全零（系统码）")


def test_correct_errors_and_erasures() -> None:
    rng = np.random.default_rng(3)
    total = 0
    t0 = time.perf_counter()
    worst = 0.0
    for trial in range(400):
        nsym = int(rng.integers(10, 150)) | 1            # 允许奇数校验位
        k = N - nsym
        msg = rng.integers(0, 256, k).astype(np.uint8)
        cw = ecc.rs_encode(msg, nsym)
        # 在容量内取 (e, s)：2e + s <= nsym
        s = int(rng.integers(0, nsym + 1))
        e = int(rng.integers(0, (nsym - s) // 2 + 1))
        pos = rng.choice(N, size=s + e, replace=False)
        r = cw.copy()
        nz = rng.integers(1, 256, size=s + e).astype(np.uint8)
        r[pos] ^= nz
        t1 = time.perf_counter()
        out = ecc.rs_decode(r, nsym, erase_pos=pos[:s])
        worst = max(worst, time.perf_counter() - t1)
        if out is None or not np.array_equal(out, cw):
            raise AssertionError(f"容量内译码失败：nsym={nsym} e={e} s={s}")
        total += 1
    dt = time.perf_counter() - t0
    check(total == 400, f"400 组随机「错误+擦除」全部精确恢复（平均 {dt/400*1000:.1f} ms，最慢 {worst*1000:.1f} ms）")


def test_beyond_capacity_is_not_silent() -> None:
    """超出能力时：要么报失败，要么得到另一个合法码字（由上层魔数 / 解密校验兜底），绝不返回非法码字。"""
    rng = np.random.default_rng(4)
    failures = mis = 0
    for _ in range(300):
        nsym = 40
        msg = rng.integers(0, 256, N - nsym).astype(np.uint8)
        cw = ecc.rs_encode(msg, nsym)
        e = nsym // 2 + int(rng.integers(1, 6))
        pos = rng.choice(N, size=e, replace=False)
        r = cw.copy()
        r[pos] ^= rng.integers(1, 256, size=e).astype(np.uint8)
        out = ecc.rs_decode(r, nsym)
        if out is None:
            failures += 1
        else:
            mis += 1
            if ecc.syndromes(out, nsym).any():
                raise AssertionError("译码返回了非法码字")
    check(failures + mis == 300, f"超能力输入：{failures} 次报告失败，{mis} 次误纠为其它合法码字（需上层校验兜底）")


def test_real_parameters() -> None:
    """本工具真实参数：码长 240，不同信息长度的往返。"""
    rng = np.random.default_rng(5)
    ok = True
    for m in (16, 24, 40, 64, 100, 140, 210):
        nsym = N - m
        msg = rng.integers(0, 256, m).astype(np.uint8)
        cw = ecc.rs_encode(msg, nsym)
        t = nsym // 2
        pos = rng.choice(N, size=t, replace=False)
        r = cw.copy()
        r[pos] ^= rng.integers(1, 256, size=t).astype(np.uint8)
        ok &= np.array_equal(ecc.rs_decode(r, nsym), cw)
        # 一半擦除 + 四分之一错误
        s = nsym // 2
        e = (nsym - s) // 2
        pos = rng.choice(N, size=s + e, replace=False)
        r = cw.copy()
        r[pos] ^= rng.integers(1, 256, size=s + e).astype(np.uint8)
        ok &= np.array_equal(ecc.rs_decode(r, nsym, erase_pos=pos[:s]), cw)
    check(ok, "真实码参数：满额纠错 / 半擦除+四分之一错误 均可恢复")


def main() -> int:
    print("== Reed-Solomon 编解码 ==")
    test_tables()
    test_generator_roots()
    test_encode_syndromes_zero()
    test_correct_errors_and_erasures()
    test_beyond_capacity_is_not_silent()
    test_real_parameters()
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
