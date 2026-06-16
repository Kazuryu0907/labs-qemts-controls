"""numba @njit 高速化版 MTS (Memetic Tabu Search) for LABS。

reference = mts.py / labs_core.py。Algorithm 1/2 を逐語で njit に移植。
正しさ最優先: energy / ΔE は labs_core と bit-exact、κ・reached 率は純 Python
reference と統計的に同等であること。

設計:
- s は int8 配列、C は int64 配列。
- TabuSearch / MTS の hot loop を @njit 関数化。
- 乱数は njit 内 np.random(各 run 先頭で np.random.seed(seed))。Python の
  random.Random とは bit-exact しないので検証は統計一致(κ ±0.03, R² ~0.85)。
- 多数の独立 run を prange で 8 コアに分散。run ごとに seed をずらして衝突回避。
- seed の種類は引数 seed_kind で選べる構造(現状 random=0 のみ実装)。

評価カウント規約(reference と同一): tabu の 1 step で N 近傍評価 = N 評価。
TTS = E* 初到達までの累積評価回数。未到達なら消費総評価回数。
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

SEED_RANDOM = 0  # seed_kind


# --- LABS core (njit) -------------------------------------------------------

@njit(cache=True)
def autocorr(s):
    """C_k for k=1..N-1 (c[0] unused). labs_core.autocorrelations と一致。"""
    n = s.shape[0]
    c = np.zeros(n, dtype=np.int64)
    for k in range(1, n):
        acc = 0
        for i in range(n - k):
            acc += s[i] * s[i + k]
        c[k] = acc
    return c


@njit(cache=True)
def energy_from_c(c):
    n = c.shape[0]
    e = 0
    for k in range(1, n):
        e += c[k] * c[k]
    return e


@njit(cache=True)
def energy_of(s):
    return energy_from_c(autocorr(s))


@njit(cache=True)
def delta_flip(s, c, j):
    """位置 j を flip したときの ΔE。s, c は変更しない。

    labs_core.LABSState.energy_delta_flip と bit-exact。
      ΔC_k = -2 * s[j] * (s[j+k] if j+k<N else 0 + s[j-k] if j-k>=0 else 0)
      ΔE   = sum_k (2 C_k ΔC_k + ΔC_k^2)
    """
    n = s.shape[0]
    sj = s[j]
    de = 0
    for k in range(1, n):
        t = 0
        if j + k < n:
            t += s[j + k]
        if j - k >= 0:
            t += s[j - k]
        dc = -2 * sj * t
        de += 2 * c[k] * dc + dc * dc
    return de


@njit(cache=True)
def apply_flip(s, c, j):
    """位置 j を実際に flip し C を更新。ΔE を返す。labs_core.flip と一致。"""
    n = s.shape[0]
    sj = s[j]
    de = 0
    for k in range(1, n):
        t = 0
        if j + k < n:
            t += s[j + k]
        if j - k >= 0:
            t += s[j - k]
        dc = -2 * sj * t
        de += 2 * c[k] * dc + dc * dc
        c[k] += dc
    s[j] = -s[j]
    return de


# --- TabuSearch (Algorithm 2, njit) -----------------------------------------

@njit(cache=True)
def tabu_search(s, c, e_star, tenure_lo_div, tenure_hi_div,
                total, budget, reached, evals_to_opt, best_energy):
    """1 個体 TabuSearch。s, c は in-place 更新。

    counter 状態 (total, reached, evals_to_opt, best_energy) はスカラで受け渡し、
    更新後の値を返す。返り値:
      (e_cur, total, reached, evals_to_opt, best_energy)
    """
    n = s.shape[0]
    e_cur = energy_from_c(c)

    # note_energy(e_cur)
    if best_energy < 0 or e_cur < best_energy:
        best_energy = e_cur
    if (not reached) and e_cur <= e_star:
        reached = True
        evals_to_opt = total

    best_local = e_cur

    m_steps = np.random.randint(0, n + 1) + n // 2  # randint(0,N) inclusive + N//2
    lo = m_steps // tenure_lo_div
    if lo < 1:
        lo = 1
    hi = m_steps // tenure_hi_div
    if hi < lo:
        hi = lo

    tabu_until = np.zeros(n, dtype=np.int64)

    for step in range(1, m_steps + 1):
        best_j = -1
        best_de = 0
        have = False
        for j in range(n):
            de = delta_flip(s, c, j)
            total += 1
            e_neighbor = e_cur + de
            is_tabu = tabu_until[j] >= step
            aspiration = e_neighbor < best_local
            if is_tabu and not aspiration:
                continue
            if (not have) or de < best_de:
                best_de = de
                best_j = j
                have = True
        if best_j < 0:
            # 全近傍 tabu → tabu 無視で最良へ(reference と同じく再評価)
            have2 = False
            for j in range(n):
                de = delta_flip(s, c, j)
                total += 1
                if (not have2) or de < best_de:
                    best_de = de
                    best_j = j
                    have2 = True

        e_cur += apply_flip(s, c, best_j)
        tenure = np.random.randint(lo, hi + 1)  # randint(lo, hi) inclusive
        tabu_until[best_j] = step + tenure
        if e_cur < best_local:
            best_local = e_cur

        # note_energy(e_cur)
        if e_cur < best_energy:
            best_energy = e_cur
        if (not reached) and e_cur <= e_star:
            reached = True
            evals_to_opt = total

        if reached or total >= budget:
            break

    return e_cur, total, reached, evals_to_opt, best_energy


# --- MTS (Algorithm 1, njit) ------------------------------------------------

@njit(cache=True)
def run_mts_core(n, e_star, seed_kind, K, p_comb, p_mut, tournament,
                 tenure_lo_div, tenure_hi_div, budget):
    """1 回の MTS run。返り値:
      (reached, evals_to_opt, best_energy, total_evals)
    evals_to_opt は reached のとき E* 初到達評価回数、未到達なら total。
    """
    # counter 状態
    total = 0
    reached = False
    evals_to_opt = -1
    best_energy = -1  # sentinel: <0 == 未設定

    # 初期集団 pop[K, n] (int8), pop_e[K]
    pop = np.empty((K, n), dtype=np.int8)
    pop_e = np.empty(K, dtype=np.int64)

    for idx in range(K):
        # seed
        if seed_kind == SEED_RANDOM:
            for b in range(n):
                pop[idx, b] = 1 if np.random.random() < 0.5 else -1
        else:
            for b in range(n):
                pop[idx, b] = 1 if np.random.random() < 0.5 else -1
        s = pop[idx].copy()
        c = autocorr(s)
        e, total, reached, evals_to_opt, best_energy = tabu_search(
            s, c, e_star, tenure_lo_div, tenure_hi_div,
            total, budget, reached, evals_to_opt, best_energy)
        pop[idx, :] = s
        pop_e[idx] = e
        if reached or total >= budget:
            if not reached:
                evals_to_opt = total
            return reached, evals_to_opt, best_energy, total

    # s* = 集団 best energy
    s_star_e = pop_e[0]
    for idx in range(1, K):
        if pop_e[idx] < s_star_e:
            s_star_e = pop_e[idx]

    child = np.empty(n, dtype=np.int8)
    while True:
        if np.random.random() < p_comb:
            # tournament(size `tournament`) で親 2 個体
            # parent i
            besti = np.random.randint(0, K)
            for _ in range(tournament - 1):
                cc = np.random.randint(0, K)
                if pop_e[cc] < pop_e[besti]:
                    besti = cc
            # parent j
            bestj = np.random.randint(0, K)
            for _ in range(tournament - 1):
                cc = np.random.randint(0, K)
                if pop_e[cc] < pop_e[bestj]:
                    bestj = cc
            # one-point crossover: child = a[:cut] + b[cut:], cut in [1, n-1]
            cut = np.random.randint(1, n)  # randint(1, n-1) inclusive
            for b in range(n):
                if b < cut:
                    child[b] = pop[besti, b]
                else:
                    child[b] = pop[bestj, b]
        else:
            # 集団から一様ランダム個体のコピー(親ではない)
            r0 = np.random.randint(0, K)
            for b in range(n):
                child[b] = pop[r0, b]

        # mutate: 各ビット独立 p_mut で flip
        for b in range(n):
            if np.random.random() < p_mut:
                child[b] = -child[b]

        s = child.copy()
        c = autocorr(s)
        e_child, total, reached, evals_to_opt, best_energy = tabu_search(
            s, c, e_star, tenure_lo_div, tenure_hi_div,
            total, budget, reached, evals_to_opt, best_energy)

        if e_child < s_star_e:
            s_star_e = e_child

        # 集団中の一様ランダム 1 個体を無条件置換
        r = np.random.randint(0, K)
        pop[r, :] = s
        pop_e[r] = e_child

        if reached or total >= budget:
            break

    if not reached:
        evals_to_opt = total
    return reached, evals_to_opt, best_energy, total


# --- 並列ドライバ -----------------------------------------------------------

@njit(parallel=True, cache=True)
def run_many(n, e_star, seeds, seed_kind, K, p_comb, p_mut, tournament,
             tenure_lo_div, tenure_hi_div, budget):
    """seeds 配列の各 seed で独立 run。8 コア prange。

    返り値の 4 配列: reached(bool), evals_to_opt(int64), best_energy(int64),
                    total_evals(int64)。
    """
    m = seeds.shape[0]
    reached = np.zeros(m, dtype=np.bool_)
    evals = np.zeros(m, dtype=np.int64)
    best = np.zeros(m, dtype=np.int64)
    totals = np.zeros(m, dtype=np.int64)
    for i in prange(m):
        np.random.seed(seeds[i])
        r, ev, be, tt = run_mts_core(
            n, e_star, seed_kind, K, p_comb, p_mut, tournament,
            tenure_lo_div, tenure_hi_div, budget)
        reached[i] = r
        evals[i] = ev
        best[i] = be
        totals[i] = tt
    return reached, evals, best, totals


# --- 便利ラッパ(非並列、単発) ---------------------------------------------

def run_mts_one(n, e_star, seed, seed_kind=SEED_RANDOM, K=100, p_comb=0.9,
                p_mut=None, tournament=2, tenure_lo_div=50, tenure_hi_div=10,
                budget=10 ** 9):
    """1 run の Python ラッパ。p_mut=None なら 1/n。"""
    if p_mut is None:
        p_mut = 1.0 / n
    np.random.seed(seed)
    r, ev, be, tt = run_mts_core(
        n, e_star, seed_kind, K, p_comb, p_mut, tournament,
        tenure_lo_div, tenure_hi_div, budget)
    return {"n": n, "reached": bool(r), "evals_to_opt": int(ev),
            "best_energy": int(be), "total_evals": int(tt)}


# ===========================================================================
# M2 seed-quality ablation: classical seed generators + symmetric injection.
# 既存関数(run_mts_core / tabu_search / run_many / run_mts_one)は一切変更しない。
# 以下はすべて追記(新関数・新定数)。reference 比較の基準は不変。
# ===========================================================================

SEED_GREEDY = 1  # 1-pass deterministic-ish greedy from random start
SEED_SA = 2      # simple SA on LABS energy


@njit(cache=True)
def _seed_greedy(n):
    """ランダム開始から 1 pass の貪欲降下シードを 1 本生成。

    返り値 (s, e, flips): s=int8 列, e=その energy, flips=評価/受理した flip 数
    (cost-matching 用の生成コスト記録)。
    開始点はランダム(決定的すぎを避ける)。各位置を順に見て ΔE<0 なら flip。
    """
    s = np.empty(n, dtype=np.int8)
    for b in range(n):
        s[b] = 1 if np.random.random() < 0.5 else -1
    c = autocorr(s)
    flips = 0
    for j in range(n):
        de = delta_flip(s, c, j)
        flips += 1
        if de < 0:
            apply_flip(s, c, j)
    e = energy_from_c(c)
    return s, e, flips


@njit(cache=True)
def _seed_sa(n, sa_steps):
    """LABS energy 上の単純 SA を 1 本走らせ best-so-far 列を返す。

    1-flip 近傍, 幾何冷却 T0->Tend, increment 評価(delta_flip)。
    返り値 (best_s, best_e, flips): flips = 提案した flip 数(= sa_steps)。
    """
    s = np.empty(n, dtype=np.int8)
    for b in range(n):
        s[b] = 1 if np.random.random() < 0.5 else -1
    c = autocorr(s)
    e = energy_from_c(c)
    best_s = s.copy()
    best_e = e
    # 冷却スケジュール: T0 は energy スケール ~ N に合わせる
    t0 = float(n)
    tend = 0.01
    if sa_steps < 1:
        sa_steps = 1
    # 幾何冷却 ratio
    ratio = (tend / t0) ** (1.0 / sa_steps)
    temp = t0
    flips = 0
    for _ in range(sa_steps):
        j = np.random.randint(0, n)
        de = delta_flip(s, c, j)
        flips += 1
        accept = False
        if de <= 0:
            accept = True
        else:
            if np.random.random() < np.exp(-de / temp):
                accept = True
        if accept:
            apply_flip(s, c, j)
            e += de
            if e < best_e:
                best_e = e
                for b in range(n):
                    best_s[b] = s[b]
        temp *= ratio
    return best_s, best_e, flips


@njit(cache=True)
def seed_best_of_m(n, kind, M, sa_steps):
    """best-of-M: M 回独立に seed 生成し最低 energy の 1 本を返す。

    返り値 (best_s, best_e, total_flips): total_flips = M 本ぶんの生成 flip 合計
    (TTS には含めない。後の cost-matching 用記録)。
    """
    if M < 1:
        M = 1
    best_s = np.empty(n, dtype=np.int8)
    best_e = -1
    total_flips = 0
    have = False
    for _ in range(M):
        if kind == SEED_SA:
            s, e, fl = _seed_sa(n, sa_steps)
        else:  # SEED_GREEDY
            s, e, fl = _seed_greedy(n)
        total_flips += fl
        if (not have) or e < best_e:
            best_e = e
            for b in range(n):
                best_s[b] = s[b]
            have = True
    return best_s, best_e, total_flips


@njit(cache=True)
def tabu_search_steps(s, c, e_star, tenure_lo_div, tenure_hi_div,
                      total, steps, budget, reached, evals_to_opt,
                      steps_to_opt, best_energy):
    """tabu_search と同一ロジックだが tabu ステップ数も別カウントする版。

    既存 tabu_search は変更しないため複製。差分は steps カウンタと
    steps_to_opt(E* 初到達時の累積ステップ数)のみ。eval カウント total は
    既存と bit-identical(同じ評価順序)。
    返り値:
      (e_cur, total, steps, reached, evals_to_opt, steps_to_opt, best_energy)
    """
    n = s.shape[0]
    e_cur = energy_from_c(c)

    if best_energy < 0 or e_cur < best_energy:
        best_energy = e_cur
    if (not reached) and e_cur <= e_star:
        reached = True
        evals_to_opt = total
        steps_to_opt = steps

    best_local = e_cur

    m_steps = np.random.randint(0, n + 1) + n // 2
    lo = m_steps // tenure_lo_div
    if lo < 1:
        lo = 1
    hi = m_steps // tenure_hi_div
    if hi < lo:
        hi = lo

    tabu_until = np.zeros(n, dtype=np.int64)

    for step in range(1, m_steps + 1):
        best_j = -1
        best_de = 0
        have = False
        for j in range(n):
            de = delta_flip(s, c, j)
            total += 1
            e_neighbor = e_cur + de
            is_tabu = tabu_until[j] >= step
            aspiration = e_neighbor < best_local
            if is_tabu and not aspiration:
                continue
            if (not have) or de < best_de:
                best_de = de
                best_j = j
                have = True
        if best_j < 0:
            have2 = False
            for j in range(n):
                de = delta_flip(s, c, j)
                total += 1
                if (not have2) or de < best_de:
                    best_de = de
                    best_j = j
                    have2 = True

        e_cur += apply_flip(s, c, best_j)
        steps += 1
        tenure = np.random.randint(lo, hi + 1)
        tabu_until[best_j] = step + tenure
        if e_cur < best_local:
            best_local = e_cur

        if e_cur < best_energy:
            best_energy = e_cur
        if (not reached) and e_cur <= e_star:
            reached = True
            evals_to_opt = total
            steps_to_opt = steps

        if reached or total >= budget:
            break

    return (e_cur, total, steps, reached, evals_to_opt, steps_to_opt,
            best_energy)


@njit(cache=True)
def run_mts_core_seeded(n, e_star, seed_kind, K, p_comb, p_mut, tournament,
                        tenure_lo_div, tenure_hi_div, budget, M, sa_steps):
    """run_mts_core と同一の MTS だが初期集団の作り方が違う版。

    - seed_kind == SEED_RANDOM: 各個体を独立ランダム(C0; run_mts_core と同じ
      意味論だが steps も数える)。
    - seed_kind == SEED_GREEDY / SEED_SA: best-of-M 古典シードを **1 本生成**し、
      K 個体すべてにその同一シードを複製(論文「single best を K=100 複製」と対称)。

    返り値:
      (reached, evals_to_opt, steps_to_opt, best_energy, total_evals,
       total_steps, seed_energy, seed_flips)
    seed_energy/seed_flips: 注入したシードの energy と生成 flip 数(複製 1 本ぶん;
    best-of-M の総 flip)。random の場合 seed_energy=-1(N/A), seed_flips=0。
    """
    total = 0
    steps = 0
    reached = False
    evals_to_opt = -1
    steps_to_opt = -1
    best_energy = -1

    pop = np.empty((K, n), dtype=np.int8)
    pop_e = np.empty(K, dtype=np.int64)

    # --- 初期シード生成 ---
    seed_energy = -1
    seed_flips = 0
    use_injected = (seed_kind == SEED_GREEDY) or (seed_kind == SEED_SA)
    injected = np.empty(n, dtype=np.int8)
    if use_injected:
        injected, seed_energy, seed_flips = seed_best_of_m(
            n, seed_kind, M, sa_steps)

    for idx in range(K):
        if use_injected:
            for b in range(n):
                pop[idx, b] = injected[b]
        else:
            for b in range(n):
                pop[idx, b] = 1 if np.random.random() < 0.5 else -1
        s = pop[idx].copy()
        c = autocorr(s)
        (e, total, steps, reached, evals_to_opt, steps_to_opt,
         best_energy) = tabu_search_steps(
            s, c, e_star, tenure_lo_div, tenure_hi_div,
            total, steps, budget, reached, evals_to_opt, steps_to_opt,
            best_energy)
        pop[idx, :] = s
        pop_e[idx] = e
        if reached or total >= budget:
            if not reached:
                evals_to_opt = total
                steps_to_opt = steps
            return (reached, evals_to_opt, steps_to_opt, best_energy,
                    total, steps, seed_energy, seed_flips)

    s_star_e = pop_e[0]
    for idx in range(1, K):
        if pop_e[idx] < s_star_e:
            s_star_e = pop_e[idx]

    child = np.empty(n, dtype=np.int8)
    while True:
        if np.random.random() < p_comb:
            besti = np.random.randint(0, K)
            for _ in range(tournament - 1):
                cc = np.random.randint(0, K)
                if pop_e[cc] < pop_e[besti]:
                    besti = cc
            bestj = np.random.randint(0, K)
            for _ in range(tournament - 1):
                cc = np.random.randint(0, K)
                if pop_e[cc] < pop_e[bestj]:
                    bestj = cc
            cut = np.random.randint(1, n)
            for b in range(n):
                if b < cut:
                    child[b] = pop[besti, b]
                else:
                    child[b] = pop[bestj, b]
        else:
            r0 = np.random.randint(0, K)
            for b in range(n):
                child[b] = pop[r0, b]

        for b in range(n):
            if np.random.random() < p_mut:
                child[b] = -child[b]

        s = child.copy()
        c = autocorr(s)
        (e_child, total, steps, reached, evals_to_opt, steps_to_opt,
         best_energy) = tabu_search_steps(
            s, c, e_star, tenure_lo_div, tenure_hi_div,
            total, steps, budget, reached, evals_to_opt, steps_to_opt,
            best_energy)

        if e_child < s_star_e:
            s_star_e = e_child

        r = np.random.randint(0, K)
        pop[r, :] = s
        pop_e[r] = e_child

        if reached or total >= budget:
            break

    if not reached:
        evals_to_opt = total
        steps_to_opt = steps
    return (reached, evals_to_opt, steps_to_opt, best_energy,
            total, steps, seed_energy, seed_flips)


@njit(parallel=True, cache=True)
def gen_seeds_per_replicate(n, kind, M, sa_steps, gen_seeds):
    """replicate ごとに best-of-M 古典シードを 1 本生成(論文の shot-set→best 対称)。

    gen_seeds[r] は replicate r 用の RNG seed。返り値:
      injected[R, n] (int8), seed_e[R] (int64), seed_fl[R] (int64)
    """
    R = gen_seeds.shape[0]
    injected = np.empty((R, n), dtype=np.int8)
    seed_e = np.zeros(R, dtype=np.int64)
    seed_fl = np.zeros(R, dtype=np.int64)
    for r in prange(R):
        np.random.seed(gen_seeds[r])
        s, e, fl = seed_best_of_m(n, kind, M, sa_steps)
        for b in range(n):
            injected[r, b] = s[b]
        seed_e[r] = e
        seed_fl[r] = fl
    return injected, seed_e, seed_fl


@njit(cache=True)
def run_mts_core_inject(n, e_star, init_pop, K, p_comb, p_mut, tournament,
                        tenure_lo_div, tenure_hi_div, budget):
    """run_mts_core_seeded と同一 MTS だが初期集団を外から渡す版。

    init_pop[K, n] (int8) を初期集団としてそのまま使う(C1/C2 では全行が
    同一の注入シード=K 複製; C0 では各行が独立ランダムを呼び出し側で用意)。
    返り値:
      (reached, evals_to_opt, steps_to_opt, best_energy, total_evals,
       total_steps)
    """
    total = 0
    steps = 0
    reached = False
    evals_to_opt = -1
    steps_to_opt = -1
    best_energy = -1

    pop = np.empty((K, n), dtype=np.int8)
    pop_e = np.empty(K, dtype=np.int64)

    for idx in range(K):
        for b in range(n):
            pop[idx, b] = init_pop[idx, b]
        s = pop[idx].copy()
        c = autocorr(s)
        (e, total, steps, reached, evals_to_opt, steps_to_opt,
         best_energy) = tabu_search_steps(
            s, c, e_star, tenure_lo_div, tenure_hi_div,
            total, steps, budget, reached, evals_to_opt, steps_to_opt,
            best_energy)
        pop[idx, :] = s
        pop_e[idx] = e
        if reached or total >= budget:
            if not reached:
                evals_to_opt = total
                steps_to_opt = steps
            return (reached, evals_to_opt, steps_to_opt, best_energy,
                    total, steps)

    s_star_e = pop_e[0]
    for idx in range(1, K):
        if pop_e[idx] < s_star_e:
            s_star_e = pop_e[idx]

    child = np.empty(n, dtype=np.int8)
    while True:
        if np.random.random() < p_comb:
            besti = np.random.randint(0, K)
            for _ in range(tournament - 1):
                cc = np.random.randint(0, K)
                if pop_e[cc] < pop_e[besti]:
                    besti = cc
            bestj = np.random.randint(0, K)
            for _ in range(tournament - 1):
                cc = np.random.randint(0, K)
                if pop_e[cc] < pop_e[bestj]:
                    bestj = cc
            cut = np.random.randint(1, n)
            for b in range(n):
                if b < cut:
                    child[b] = pop[besti, b]
                else:
                    child[b] = pop[bestj, b]
        else:
            r0 = np.random.randint(0, K)
            for b in range(n):
                child[b] = pop[r0, b]

        for b in range(n):
            if np.random.random() < p_mut:
                child[b] = -child[b]

        s = child.copy()
        c = autocorr(s)
        (e_child, total, steps, reached, evals_to_opt, steps_to_opt,
         best_energy) = tabu_search_steps(
            s, c, e_star, tenure_lo_div, tenure_hi_div,
            total, steps, budget, reached, evals_to_opt, steps_to_opt,
            best_energy)

        if e_child < s_star_e:
            s_star_e = e_child

        r = np.random.randint(0, K)
        pop[r, :] = s
        pop_e[r] = e_child

        if reached or total >= budget:
            break

    if not reached:
        evals_to_opt = total
        steps_to_opt = steps
    return (reached, evals_to_opt, steps_to_opt, best_energy, total, steps)


@njit(parallel=True, cache=True)
def run_many_inject(n, e_star, run_seeds, injected_per_run, use_inject,
                    K, p_comb, p_mut, tournament,
                    tenure_lo_div, tenure_hi_div, budget):
    """各 run の初期集団を組み立てて run_mts_core_inject を独立実行。

    run_seeds[i]: run i の MTS 内部 RNG seed。
    injected_per_run[i, n] (int8): run i に注入する同一シード(K 複製の 1 本)。
      use_inject==False のとき injected_per_run は無視し各個体を独立ランダムで埋める
      (C0; ただし埋める乱数も MTS RNG から引くので run_mts_core と統計同等)。
    返り値 6 配列:
      reached, evals(eval-TTS), steps(step-TTS), best, totals_eval, (dummy)
    """
    m = run_seeds.shape[0]
    reached = np.zeros(m, dtype=np.bool_)
    evals = np.zeros(m, dtype=np.int64)
    steps_arr = np.zeros(m, dtype=np.int64)
    best = np.zeros(m, dtype=np.int64)
    totals = np.zeros(m, dtype=np.int64)
    for i in prange(m):
        np.random.seed(run_seeds[i])
        init_pop = np.empty((K, n), dtype=np.int8)
        if use_inject:
            for idx in range(K):
                for b in range(n):
                    init_pop[idx, b] = injected_per_run[i, b]
        else:
            for idx in range(K):
                for b in range(n):
                    init_pop[idx, b] = (
                        1 if np.random.random() < 0.5 else -1)
        (r, ev, st, be, tt, sp) = run_mts_core_inject(
            n, e_star, init_pop, K, p_comb, p_mut, tournament,
            tenure_lo_div, tenure_hi_div, budget)
        reached[i] = r
        evals[i] = ev
        steps_arr[i] = st
        best[i] = be
        totals[i] = tt
    return reached, evals, steps_arr, best, totals, totals


# ===========================================================================
# C3: distinct-greedy pool injection (no replication).
# 仮説検証用の追加統制。論文の「single best を K 複製」(C1/C2)に対し、C3 は
# 「相異なる greedy シード K 本(複製なし)」を初期集団とする。複製が集団多様性を
# 殺して小 N の TTS を膨らませる artifact なら、C3 では小 N ペナルティが消える。
# 既存関数(run_mts_core_inject / run_many_inject 等)は一切変更せず、初期集団の
# 作り方のみ差し替えた新関数を追記する。評価順序・乱数消費は inject 版と完全同一。
# ===========================================================================


@njit(parallel=True, cache=True)
def gen_pool_per_replicate(n, K, gen_seeds):
    """replicate ごとに相異なる独立 greedy シード K 本を生成(複製なし)。

    各 replicate r で np.random.seed(gen_seeds[r]) し、K 本の独立 greedy シードを
    生成する。各シードは _seed_greedy と同一ロジック(ランダム初期列 → 各位置を
    順に ΔE<0 なら flip する 1 pass 貪欲降下 = best-of-1 相当)。
    gen_seeds[r] は replicate r 用の RNG seed。返り値:
      pools[R, K, n] (int8), pool_e[R, K] (int64), pool_fl[R] (int64)
    pool_fl[r] は replicate r の K 本ぶんの生成 flip 合計(生成コスト記録)。
    """
    R = gen_seeds.shape[0]
    pools = np.empty((R, K, n), dtype=np.int8)
    pool_e = np.zeros((R, K), dtype=np.int64)
    pool_fl = np.zeros(R, dtype=np.int64)
    for r in prange(R):
        np.random.seed(gen_seeds[r])
        tot_fl = 0
        for idx in range(K):
            # _seed_greedy と同一の貪欲降下(best-of-1)。K 本それぞれ独立。
            s, e, fl = _seed_greedy(n)
            for b in range(n):
                pools[r, idx, b] = s[b]
            pool_e[r, idx] = e
            tot_fl += fl
        pool_fl[r] = tot_fl
    return pools, pool_e, pool_fl


@njit(parallel=True, cache=True)
def run_many_pool(n, e_star, run_seeds, pools, rep_idx,
                  K, p_comb, p_mut, tournament,
                  tenure_lo_div, tenure_hi_div, budget):
    """run_many_inject の pool 版。初期集団を pool の K 本そのまま(複製なし)で組む。

    run_seeds[i]: run i の MTS 内部 RNG seed。
    pools[R, K, n] (int8): replicate ごとの K 本シードプール。
    rep_idx[i]: run i が属する replicate index(呼び出し側で i // S を配列化して渡す)。
      run i の初期集団は pools[rep_idx[i]] の K 本をそのまま使う(複製ではなく
      K 本それぞれ)。

    初期集団の作り方以外は run_many_inject と完全同一: RNG seed の引き方、
    init_pop 組み立て中の乱数非消費、run_mts_core_inject の呼び出し、評価順序・
    eval/step カウント・tabu・combine/mutate・置換則すべて同一。
    返り値 6 配列(run_many_inject と同形式):
      reached, evals(eval-TTS), steps(step-TTS), best, totals_eval, (dummy)
    """
    m = run_seeds.shape[0]
    reached = np.zeros(m, dtype=np.bool_)
    evals = np.zeros(m, dtype=np.int64)
    steps_arr = np.zeros(m, dtype=np.int64)
    best = np.zeros(m, dtype=np.int64)
    totals = np.zeros(m, dtype=np.int64)
    for i in prange(m):
        np.random.seed(run_seeds[i])
        # 初期集団 = pool の K 本そのまま(複製なし)。乱数は消費しない。
        init_pop = np.empty((K, n), dtype=np.int8)
        ri = rep_idx[i]
        for idx in range(K):
            for b in range(n):
                init_pop[idx, b] = pools[ri, idx, b]
        (r, ev, st, be, tt, sp) = run_mts_core_inject(
            n, e_star, init_pop, K, p_comb, p_mut, tournament,
            tenure_lo_div, tenure_hi_div, budget)
        reached[i] = r
        evals[i] = ev
        steps_arr[i] = st
        best[i] = be
        totals[i] = tt
    return reached, evals, steps_arr, best, totals, totals


if __name__ == "__main__":
    import sys
    import time
    from labs_optima import estar

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 13
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    es = estar(n)
    # warmup compile
    _ = run_mts_one(8, estar(8), 0, budget=200000)
    t0 = time.time()
    res = run_mts_one(n, es, seed, budget=5_000_000)
    dt = time.time() - t0
    print(f"N={n} E*={es} reached={res['reached']} "
          f"TTS={res['evals_to_opt']} best={res['best_energy']} "
          f"total_evals={res['total_evals']} time={dt:.2f}s")
