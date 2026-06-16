"""忠実再現系 MTS (Memetic Tabu Search) for LABS。

出典: arXiv:2511.04553 "Scaling advantage with quantum-enhanced memetic tabu
search for LABS" Appendix F の擬似コードに準拠。比較の公平性担保が目的。

設計方針:
- 目的関数評価は labs_core.LABSState の 1-flip 増分評価(O(N))のみを使う。
- **評価カウント** = energy_delta_flip / flip の呼び出し回数。TabuSearch の各ステップで
  N 近傍を評価するので 1 step = N 評価。TTS はこの累積カウントで測る。
- シードは注入式(seed_fn)。random / greedy / SA / DCQO を差し替え、後段の
  「シード品質 vs スケーリング指数 κ」測定にそのまま使う。
- 全乱数は明示 Random(seed) 経由 → 再現性。

擬似コードの曖昧点(plan §7 で要追跡):
- TabuSearch ステップ数 M = randint(0,N) + floor(N/2) ∈ [N/2, 3N/2]
- タブー期間 = t + randint(θ_min, θ_max)。論文表記 θ_min,θ_max の対応が曖昧
  (M/10 vs M/50)。ここでは両解釈を tenure_lo/tenure_hi 係数で切替可能にし、
  既定は [M//50, M//10] とする(感度分析は別途)。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from labs_core import LABSState


# --- シード生成器(注入式) -------------------------------------------------

def seed_random(n: int, rng: random.Random) -> List[int]:
    return [rng.choice((1, -1)) for _ in range(n)]


def seed_all_ones(n: int, rng: random.Random) -> List[int]:
    return [1] * n


SeedFn = Callable[[int, random.Random], List[int]]


# --- 評価カウンタ付き探索 ---------------------------------------------------

@dataclass
class TTSResult:
    n: int
    reached: bool          # certified optimum E* に到達したか
    evals_to_opt: int      # E* 初到達までの累積評価回数(未到達なら全予算)
    best_energy: int       # 探索中に見た最小エネルギー
    total_evals: int       # 消費した総評価回数


@dataclass
class MTSConfig:
    K: int = 100               # 集団サイズ
    p_comb: float = 0.9        # 交叉適用確率
    p_mut: Optional[float] = None  # ビット毎 flip 確率(None なら 1/N)
    tournament: int = 2        # トーナメントサイズ
    tenure_lo_div: int = 50    # tabu tenure 下限 = M // tenure_lo_div
    tenure_hi_div: int = 10    # tabu tenure 上限 = M // tenure_hi_div
    max_evals: int = 10 ** 9   # 評価予算(TTS 未到達の打ち切り)
    max_generations: int = 10 ** 9


def tabu_search(
    st: LABSState,
    rng: random.Random,
    e_star: int,
    counter: "EvalCounter",
    tenure_lo_div: int = 50,
    tenure_hi_div: int = 10,
) -> int:
    """1 個体に対する TabuSearch(Appendix F)。返り値 = 探索後の現在エネルギー。

    st は in-place 更新。counter に評価回数を加算し、E* 初到達を記録する。
    1-flip 近傍、ステップ数 M=randint(0,N)+N//2、aspiration あり。
    """
    n = st.n
    e_cur = st.energy()
    counter.note_energy(e_cur, st.s)
    best_local = e_cur

    m_steps = rng.randint(0, n) + n // 2
    # tabu tenure は [M//tenure_hi_div, M//tenure_lo_div](小さい方が下限)
    lo = max(1, m_steps // tenure_lo_div)
    hi = max(lo, m_steps // tenure_hi_div)

    tabu_until = [0] * n  # 各位置が解禁される step
    for step in range(1, m_steps + 1):
        best_j = -1
        best_de = None
        # 全 N 近傍を増分評価(= N 評価)
        for j in range(n):
            de = st.energy_delta_flip(j)
            counter.add(1)
            e_neighbor = e_cur + de
            # admissible iff TabuList[i] < t  (Algorithm 2)
            is_tabu = tabu_until[j] >= step
            aspiration = e_neighbor < best_local
            if is_tabu and not aspiration:
                continue
            if best_de is None or de < best_de:
                best_de = de
                best_j = j
        if best_j < 0:
            # 全近傍 tabu(まれ)→ tabu 無視で最良へ
            for j in range(n):
                de = st.energy_delta_flip(j)
                counter.add(1)
                if best_de is None or de < best_de:
                    best_de = de
                    best_j = j
        # 着手
        e_cur += st.flip(best_j)
        tenure = rng.randint(lo, hi)
        tabu_until[best_j] = step + tenure
        if e_cur < best_local:
            best_local = e_cur
        counter.note_energy(e_cur, st.s)
        if counter.reached or counter.total >= counter.budget:
            break
    return e_cur


class EvalCounter:
    """評価回数の累積と E* 初到達の記録。"""

    __slots__ = ("total", "e_star", "reached", "evals_to_opt", "best_energy",
                 "budget")

    def __init__(self, e_star: int, budget: int):
        self.total = 0
        self.e_star = e_star
        self.reached = False
        self.evals_to_opt = -1
        self.best_energy = None
        self.budget = budget

    def add(self, k: int) -> None:
        self.total += k

    def note_energy(self, e: int, s) -> None:
        if self.best_energy is None or e < self.best_energy:
            self.best_energy = e
        if not self.reached and e <= self.e_star:
            self.reached = True
            self.evals_to_opt = self.total


def combine_one_point(a: List[int], b: List[int], rng: random.Random) -> List[int]:
    """一点交叉(切断点一様)。"""
    n = len(a)
    cut = rng.randint(1, n - 1)
    return a[:cut] + b[cut:]


def mutate(s: List[int], p_mut: float, rng: random.Random) -> List[int]:
    return [(-x if rng.random() < p_mut else x) for x in s]


def tournament_select(pop_energy: List[int], k: int, rng: random.Random) -> int:
    """トーナメント選択。energy 最小(=最良)の index を返す。"""
    best = rng.randrange(len(pop_energy))
    for _ in range(k - 1):
        c = rng.randrange(len(pop_energy))
        if pop_energy[c] < pop_energy[best]:
            best = c
    return best


def run_mts(
    n: int,
    e_star: int,
    seed_fn: SeedFn,
    rng: random.Random,
    cfg: MTSConfig = MTSConfig(),
) -> TTSResult:
    """1 回の MTS run。E* 初到達までの評価回数(TTS)を返す。

    集団 K 個を seed_fn で初期化 → 各個体 TabuSearch → 世代ループ
    (tournament 選択 + 交叉 + 変異 + TabuSearch)。
    """
    p_mut = cfg.p_mut if cfg.p_mut is not None else 1.0 / n
    counter = EvalCounter(e_star, cfg.max_evals)

    # 初期集団
    pop: List[List[int]] = [seed_fn(n, rng) for _ in range(cfg.K)]
    pop_e: List[int] = []
    for s in pop:
        st = LABSState(s)
        e = tabu_search(st, rng, e_star, counter,
                        cfg.tenure_lo_div, cfg.tenure_hi_div)
        pop[len(pop_e)] = st.s
        pop_e.append(e)
        if counter.reached or counter.total >= cfg.max_evals:
            return _result(n, counter)

    # 世代ループ(Algorithm 1)
    # s* = 集団外で保持する best。reached/TTS は EvalCounter が全 c の min を
    # 追跡するので counter 側で判定する(s* と一致)。
    s_star_e = min(pop_e)
    for _gen in range(cfg.max_generations):
        if rng.random() < cfg.p_comb:
            # L5-6: tournament(size 2)で親 2 個体を選び一点交叉
            i = tournament_select(pop_e, cfg.tournament, rng)
            j = tournament_select(pop_e, cfg.tournament, rng)
            child = combine_one_point(pop[i], pop[j], rng)
        else:
            # L8: 集団から一様ランダムに選んだ個体のコピー
            child = list(pop[rng.randrange(cfg.K)])
        child = mutate(child, p_mut, rng)
        st = LABSState(child)
        e_child = tabu_search(st, rng, e_star, counter,
                              cfg.tenure_lo_div, cfg.tenure_hi_div)
        # L11: s* の更新のみ(集団は触らない)
        if e_child < s_star_e:
            s_star_e = e_child
        # L13: 集団中の一様ランダムな 1 個体を c で無条件置換
        r = rng.randrange(cfg.K)
        pop[r] = st.s
        pop_e[r] = e_child
        if counter.reached or counter.total >= cfg.max_evals:
            break

    return _result(n, counter)


def _result(n: int, counter: EvalCounter) -> TTSResult:
    return TTSResult(
        n=n,
        reached=counter.reached,
        evals_to_opt=counter.evals_to_opt if counter.reached else counter.total,
        best_energy=counter.best_energy,
        total_evals=counter.total,
    )


if __name__ == "__main__":
    import sys
    import time

    from labs_optima import estar

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 13
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    es = estar(n)
    rng = random.Random(seed)
    cfg = MTSConfig(max_evals=5_000_000)
    t0 = time.time()
    res = run_mts(n, es, seed_random, rng, cfg)
    dt = time.time() - t0
    print(f"N={n} E*={es} reached={res.reached} "
          f"TTS={res.evals_to_opt} best={res.best_energy} "
          f"total_evals={res.total_evals} time={dt:.2f}s")
