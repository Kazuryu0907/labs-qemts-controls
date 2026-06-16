"""LABS certified optimum (最小サイドローブエネルギー E*) のテーブルと検証。

TTS は「E* 初到達までの評価回数」で測る → E* が間違うと TTS が全部狂う。
方針: hallucination を排し、Gray-code brute force で **検証済み** E* を作る。
N が大きく brute 不能な領域は文献値(後述 LITERATURE)を入れ、重なる N で
brute と一致することを確認してから信頼する。

Gray-code brute force:
  s_0=+1 固定(全体符号反転対称で E* 不変)。残り N-1 ビットを binary-reflected
  Gray code で全列挙。各ステップは 1 ビット flip のみ → LABSState.flip で O(N)。
  全体 O(N * 2^(N-1))。N<=26 程度まで現実的。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from labs_core import LABSState


def gray_brute_optimum(n: int) -> Tuple[int, list]:
    """検証済み E*(n) と、それを達成する 1 つの列を返す。s_0=+1 固定。

    返り値: (E_star, best_sequence)
    """
    if n == 1:
        return 0, [1]
    s = [1] * n  # s_0=+1, 残りも +1 から開始
    st = LABSState(s)
    e = st.energy()  # running energy(flip の ΔE で更新、再計算しない)
    best_e = e
    best_seq = list(st.s)
    total = 1 << (n - 1)  # 2^(n-1) 列(s_0 固定)
    # Gray code: ステップ i で flip する自由ビット index = i の trailing zeros
    # 自由ビット index b (0..n-2) ↔ 実位置 b+1
    for i in range(1, total):
        b = (i & -i).bit_length() - 1  # number of trailing zeros of i
        e += st.flip(b + 1)
        if e < best_e:
            best_e = e
            best_seq = list(st.s)
    return best_e, best_seq


# ---------------------------------------------------------------------------
# Certified optimum テーブル E*(N), N=1..66。
# 出典: OEIS A102780 "Ground states of the Bernasconi model"(= min Σ C_g^2)。
#   https://oeis.org/A102780
#   a(N) = 最小サイドローブエネルギー。F*(N) = N^2 / (2 a(N))。
#   N<=60 は Mertens (1996/open.dat)、a(61)-a(66) は Packebusch-Mertens 2016
#   (J. Phys. A 49 165001) を Mertens 本人が 2024-01 に追加。exact branch-and-bound。
# 検証: 本実装の gray_brute_optimum と N=2..24 で 23/23 bit-exact 一致
#   (test_labs_optima.py::test_table_matches_brute)。
# offset=1: ESTAR_TABLE[N] が a(N)。
# ---------------------------------------------------------------------------
ESTAR_TABLE: Dict[int, int] = {N: e for N, e in enumerate(
    [
        0, 1, 1, 2, 2, 7, 3, 8, 12, 13,        # N=1..10
        5, 10, 6, 19, 15, 24, 32, 25, 29, 26,  # N=11..20
        26, 39, 47, 36, 36, 45, 37, 50, 62, 59,  # N=21..30
        67, 64, 64, 65, 73, 82, 86, 87, 99, 108,  # N=31..40
        108, 101, 109, 122, 118, 131, 135, 140, 136, 153,  # N=41..50
        153, 166, 170, 175, 171, 192, 188, 197, 205, 218,  # N=51..60
        226, 235, 207, 208, 240, 257,          # N=61..66
    ],
    start=1,
)}


def estar(n: int) -> Optional[int]:
    """certified E*(n)。N<=66 は OEIS A102780(検証済み)。範囲外は None。"""
    return ESTAR_TABLE.get(n)


def fstar(n: int) -> Optional[float]:
    """certified 最大メリットファクタ F*(n) = n^2 / (2 E*(n))。"""
    e = estar(n)
    if e is None:
        return None
    return float("inf") if e == 0 else (n * n) / (2.0 * e)


if __name__ == "__main__":
    import sys
    import time

    hi = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print(f"{'N':>3} {'E*':>6} {'F*':>8} {'time_s':>8}")
    for n in range(2, hi + 1):
        t0 = time.time()
        e, seq = gray_brute_optimum(n)
        dt = time.time() - t0
        f = (n * n) / (2.0 * e) if e else float("inf")
        print(f"{n:>3} {e:>6} {f:>8.3f} {dt:>8.2f}", flush=True)
