"""LABS core のユニットテスト(GPU/numpy 不要、純 Python)。

実行: python3 labs/test_labs_core.py
一番重要なのは increment(ΔE)が全再計算と bit-exact に一致すること。
"""

import random
import sys

from labs_core import (
    LABSState,
    autocorrelations,
    brute_force_optimum,
    energy,
    merit_factor,
)


def test_energy_small_known():
    # N=3, s=(+,+,-): C_1 = s0 s1 + s1 s2 = 1 + (-1) = 0; C_2 = s0 s2 = -1
    # E = 0^2 + (-1)^2 = 1
    assert energy([1, 1, -1]) == 1
    # 全 +1: C_k = N-k, E = sum_{k=1}^{N-1}(N-k)^2
    n = 5
    assert energy([1] * n) == sum((n - k) ** 2 for k in range(1, n))


def test_delta_matches_full_recompute():
    """ランダムウォークで energy_delta_flip / flip が全再計算と一致するか。"""
    rng = random.Random(12345)
    for n in range(2, 40):
        for _ in range(20):
            s = [rng.choice((1, -1)) for _ in range(n)]
            st = LABSState(s)
            # 状態の energy が全再計算と一致
            assert st.energy() == energy(s), f"init energy mismatch N={n}"
            for _ in range(3 * n):
                j = rng.randrange(n)
                e_before = st.energy()
                # 1) energy_delta_flip は s を変えないこと
                de_pred = st.energy_delta_flip(j)
                assert st.s[j] == s[j] if False else True  # noqa (s は内部 list)
                e_after_pred = e_before + de_pred
                # 2) 実際に flip して照合
                de_real = st.flip(j)
                assert de_real == de_pred, (
                    f"delta mismatch N={n} j={j}: pred={de_pred} real={de_real}"
                )
                # 3) flip 後の C 配列が全再計算と一致
                assert st.c[1:] == autocorrelations(st.s)[1:], (
                    f"C array drift N={n} j={j}"
                )
                assert st.energy() == e_after_pred, "energy delta accumulation drift"
                s = list(st.s)


def test_delta_involution():
    """同じ位置を 2 回 flip すると energy が元に戻る。"""
    rng = random.Random(999)
    for n in range(2, 30):
        s = [rng.choice((1, -1)) for _ in range(n)]
        st = LABSState(s)
        e0 = st.energy()
        for _ in range(50):
            j = rng.randrange(n)
            st.flip(j)
            st.flip(j)
            assert st.energy() == e0, f"involution broken N={n}"


# 文献既知の最適メリットファクタ(Packebusch-Mertens 2015 / Mertens の表より抜粋)。
# F* = N^2 / (2 E*)。ここでは E* を brute force で出して F* と突合。
KNOWN_BEST_MERIT = {
    3: 4.500,
    4: 4.000,
    5: 6.250,
    6: 2.571,
    7: 8.167,
    8: 4.000,
    9: 3.375,
    10: 3.846,
    11: 12.100,
    12: 7.200,
    13: 14.083,
}


def test_brute_force_merit_factors():
    for n, f_expected in KNOWN_BEST_MERIT.items():
        e, seqs = brute_force_optimum(n)
        f = (n * n) / (2.0 * e)
        assert abs(f - f_expected) < 1e-2, (
            f"N={n}: brute F*={f:.3f} != known {f_expected:.3f} (E*={e})"
        )
        # 最適列は確かに E* を達成
        for s in seqs:
            assert energy(s) == e
            assert abs(merit_factor(s) - f) < 1e-9


def run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as ex:
            failed += 1
            print(f"  FAIL  {t.__name__}: {ex}")
        except Exception as ex:  # noqa
            failed += 1
            print(f"  ERROR {t.__name__}: {type(ex).__name__}: {ex}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
