"""LABS (Low Autocorrelation Binary Sequences) core primitives.

ミッション: QE-MTS (arXiv:2511.04553) 反証/検証キャンペーンの土台。
本ファイルは GPU 非依存・純 Python(numpy 任意)。一番バグりやすい
1-flip O(N) 増分評価を全再計算と brute force で突合できるようにする。

定義(2511.04553 / Packebusch-Mertens 2015 準拠):
  s ∈ {+1,-1}^N
  非周期自己相関 C_k = sum_{i=1}^{N-k} s_i s_{i+k},  k = 1..N-1
  サイドローブエネルギー E(s) = sum_{k=1}^{N-1} C_k^2     ← これを最小化
  メリットファクタ F(s) = N^2 / (2 E(s))

TTS は「certified optimum E* への初到達までの目的関数評価回数」で測る。
評価 1 回 = energy_delta_flip 1 回(增分評価)を 1 評価と数える運用。
"""

from __future__ import annotations

from itertools import product
from typing import List, Sequence, Tuple


def autocorrelations(s: Sequence[int]) -> List[int]:
    """C_k for k=1..N-1. s は ±1 の列。"""
    n = len(s)
    cs = [0] * n  # index k, cs[0] unused (C_0 = N)
    for k in range(1, n):
        acc = 0
        for i in range(n - k):
            acc += s[i] * s[i + k]
        cs[k] = acc
    return cs


def energy(s: Sequence[int]) -> int:
    """サイドローブエネルギー E(s) = sum_k C_k^2(全再計算, O(N^2))。"""
    cs = autocorrelations(s)
    return sum(c * c for c in cs[1:])


def merit_factor(s: Sequence[int]) -> float:
    n = len(s)
    e = energy(s)
    return float("inf") if e == 0 else (n * n) / (2.0 * e)


class LABSState:
    """1-flip 増分評価つきの LABS 状態。

    内部に s と C_k 配列を保持。flip(j) で O(N) 更新。
    energy_delta_flip(j) は s を変えずに ΔE を返す(評価カウント用)。

    増分の導出:
      C_k = sum_{i=1}^{N-k} s_i s_{i+k}。位置 j(0-indexed)は
      C_k の中で (i=j, 項 s_j s_{j+k}; j+k<N のとき) と
      (i=j-k, 項 s_{j-k} s_j; j-k>=0 のとき) に現れる。
      s_j -> -s_j で ΔC_k = -2 * s_j * (s_{j+k}[j+k<N] + s_{j-k}[j-k>=0])。
      ここで s_j は flip 前の値。
      ΔE = sum_k (2 C_k ΔC_k + ΔC_k^2)。各 k は O(N) → 1 flip O(N)。
    """

    __slots__ = ("n", "s", "c")

    def __init__(self, s: Sequence[int]):
        self.n = len(s)
        self.s = list(s)
        self.c = autocorrelations(self.s)  # c[k], k=1..n-1

    def energy(self) -> int:
        return sum(ck * ck for ck in self.c[1:])

    def _delta_c(self, j: int) -> List[int]:
        """flip(j) による各 k の ΔC_k を返す(s は変えない)。"""
        n, s = self.n, self.s
        sj = s[j]
        dc = [0] * n
        for k in range(1, n):
            t = 0
            if j + k < n:
                t += s[j + k]
            if j - k >= 0:
                t += s[j - k]
            dc[k] = -2 * sj * t
        return dc

    def energy_delta_flip(self, j: int) -> int:
        """位置 j を flip したときの ΔE。s は変更しない。"""
        dc = self._delta_c(j)
        c = self.c
        de = 0
        for k in range(1, self.n):
            de += 2 * c[k] * dc[k] + dc[k] * dc[k]
        return de

    def flip(self, j: int) -> int:
        """位置 j を実際に flip し、C 配列を更新。ΔE を返す。"""
        dc = self._delta_c(j)
        c = self.c
        de = 0
        for k in range(1, self.n):
            de += 2 * c[k] * dc[k] + dc[k] * dc[k]
            c[k] += dc[k]
        self.s[j] = -self.s[j]
        return de


def brute_force_optimum(n: int) -> Tuple[int, List[List[int]]]:
    """N<=~22 用。最小エネルギーと、それを達成する全列(s_0=+1 固定で半分)を返す。

    s_0=+1 に固定(全体符号反転対称性で最適値は不変)。
    """
    best_e = None
    best_seqs: List[List[int]] = []
    for tail in product((1, -1), repeat=n - 1):
        s = [1, *tail]
        e = energy(s)
        if best_e is None or e < best_e:
            best_e = e
            best_seqs = [s]
        elif e == best_e:
            best_seqs.append(s)
    return best_e, best_seqs


if __name__ == "__main__":
    # 既知のメリットファクタの目安をいくつか表示
    for n in range(3, 14):
        e, seqs = brute_force_optimum(n)
        mf = (n * n) / (2.0 * e) if e else float("inf")
        print(f"N={n:2d}  E*={e:4d}  F*={mf:6.3f}  #opt(s0=+1)={len(seqs)}")
