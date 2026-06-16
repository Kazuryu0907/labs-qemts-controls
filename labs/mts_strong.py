"""強古典ベースライン MTS (Gallardo-Cotta-Fernández memetic-tabu / JPMorgan tenure)。

reference = results/labs_strong_baseline_spec_20260611.md §1.2、および
github.com/borkob/git_labs solvers/lssMAts-lssRRts/src/(GA.c / TabuSearch.c /
EfficientFlip.c, WebFetch で確認)。スタイルは labs/mts_numba.py に合わせる
(@njit hot loop, int8 列 / int64 C, run ごと np.random.seed, prange ドライバ)。

mts_numba.py(Kipu 流)とは別ファイル・別実装(あちらは変更禁止)。差分の核は
tabu tenure の係数:
  - tenure_mode == 0 (JPMorgan; 仕様書 §1.2 推奨):
        minTabu = floor(0.10 * maxIter), maxTabu = floor(0.12 * maxIter)
        → min < max で正常。t + random_int(minTabu, maxTabu)。
  - tenure_mode == 1 (Kipu swap 解釈; mts_numba.py 互換):
        lo = floor(maxIter / 50), hi = floor(maxIter / 10), 下限 1
        → mts_numba.tabu_search の tenure_lo_div=50 / tenure_hi_div=10 と同値。
これにより「Kipu の弱 tenure が κ を 1.32→1.37 に劣化させる」仮説を、同一
コードベースの片方のフラグだけで直接テストできる。

git_labs C 参照実装との既知構造差(WebFetch で確認、本実装の選択を明記):
  1. TabuSearch.c の tenure は MinTabu=maxIter/10, MaxTabu=maxIter/50(=Kipu と
     同一の "逆転" 順)。本実装の tenure_mode==1 がこれに対応。JPMorgan 擬似コード
     (仕様書)は 0.10/0.12·maxIter で、これが tenure_mode==0(デフォルト)。
     → 仕様書の「JPMorgan 版」は git_labs C 実装の係数とは一致しない(仕様書 §1.4
       も Kipu θmin=M/10>θmax=M/50 を弱点として挙げており、C 実装はその係数側)。
  2. GA.c の crossover は **一様交叉**(各ビット独立に親選択)。本実装は仕様書
     §1.2 / JPMorgan 擬似コードに従い **単点交叉**。フラグ xover_mode で一様にも
     切替可(0=単点[既定], 1=一様)。
  3. GA.c の置換は「重複回避つきランダム置換」(child が集団内に既在なら置換せず)。
     本実装は仕様書の「一様ランダム個体を無条件置換」を採用(mts_numba.py と同じ)。
  4. EfficientFlip.c は系列対称性で半分のビット((N+1)/2)のみ flip 候補にする。
     本実装は全 N ビットを評価(O(N) 増分は同じ、評価数が ~2 倍で保守的)。eval
     カウント規約(1 step ≈ N evals)が mts_numba.py と揃う。
     → UNRESOLVED: 半分ビット最適化は κ の底を変えない(prefactor のみ)が、
       git_labs testRuns/ との eval 絶対数突合せには寄与しない(取得せず)。

評価カウント規約(mts_numba.py と同一): tabu 1 step で全 admissible 近傍 ≈ N
評価。eval-TTS = E* 初到達までの累積評価数、step-TTS = tabu ステップ数。
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

# seed-injection モード(mts_numba.py の SEED_* と同義)
SEED_RANDOM = 0  # 各個体を独立ランダム(ベースライン)
SEED_GREEDY = 1  # best-of-M greedy シードを 1 本生成し K 複製

# tabu tenure モード
TENURE_JPMORGAN = 0  # minTabu=0.10*maxIter, maxTabu=0.12*maxIter(正常 min<max)
TENURE_KIPU = 1      # lo=maxIter/50, hi=maxIter/10(mts_numba 互換、下限 1)

# crossover モード
XOVER_ONEPOINT = 0   # 単点交叉(仕様書/JPMorgan)
XOVER_UNIFORM = 1    # 一様交叉(git_labs GA.c)


# --- LABS core (njit) -------------------------------------------------------

@njit(cache=True)
def autocorr(s):
    """C_k for k=1..N-1 (c[0] unused)。labs_core.autocorrelations と一致。"""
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
def delta_flip(s, c, j):
    """位置 j を flip したときの ΔE。s, c は不変。labs_core と bit-exact。

      ΔC_k = -2 * s[j] * (s[j+k][j+k<N] + s[j-k][j-k>=0])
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


# --- tenure 計算(モード分岐) ----------------------------------------------

@njit(cache=True)
def _tenure_bounds(max_iter, tenure_mode):
    """maxIter から tabu tenure の (lo, hi) を計算。返り値は random_int(lo, hi)
    包含両端で使う(後で hi+1 を渡す)。

    JPMorgan (mode 0): lo=floor(0.10*maxIter), hi=floor(0.12*maxIter)。
    Kipu     (mode 1): lo=floor(maxIter/50), hi=floor(maxIter/10)。
    どちらも下限 1、hi<lo なら hi=lo に補正(small N で 0 になるのを防ぐ)。
    """
    if tenure_mode == TENURE_KIPU:
        lo = max_iter // 50
        hi = max_iter // 10
    else:  # TENURE_JPMORGAN
        # floor(0.10*M)=M//10, floor(0.12*M)= (12*M)//100
        lo = max_iter // 10
        hi = (12 * max_iter) // 100
    if lo < 1:
        lo = 1
    if hi < lo:
        hi = lo
    return lo, hi


# --- TabuSearch (内側局所改善器, njit) --------------------------------------

@njit(cache=True)
def tabu_search(s, c, e_star, tenure_mode,
                total, steps, budget, reached, evals_to_opt,
                steps_to_opt, best_energy):
    """1 個体 TabuSearch(仕様書 §1.2 内側)。s, c は in-place 更新。

    counter 状態(total, steps, reached, evals_to_opt, steps_to_opt,
    best_energy)はスカラで受け渡し、更新後の値を返す:
      (e_cur, total, steps, reached, evals_to_opt, steps_to_opt, best_energy)

    1 step = admissible 近傍(全 N ビット中、非 tabu または aspiration を満たす
    もの)を全評価し ΔE 最小の i* を 1-flip。tabu_until[i*] = step + tenure。
    eval カウント total は近傍評価ごとに +1(mts_numba.py と同規約)。
    """
    n = s.shape[0]
    e_cur = energy_from_c(c)

    # note_energy(e_cur)
    if best_energy < 0 or e_cur < best_energy:
        best_energy = e_cur
    if (not reached) and e_cur <= e_star:
        reached = True
        evals_to_opt = total
        steps_to_opt = steps

    best_local = e_cur

    # maxIter = random_int(N/2, 3N/2):  N//2 + randint(0,N) 包含
    max_iter = np.random.randint(0, n + 1) + n // 2
    lo, hi = _tenure_bounds(max_iter, tenure_mode)

    tabu_until = np.zeros(n, dtype=np.int64)

    for step in range(1, max_iter + 1):
        best_j = -1
        best_de = 0
        have = False
        for j in range(n):
            de = delta_flip(s, c, j)
            total += 1
            e_neighbor = e_cur + de
            is_tabu = tabu_until[j] >= step
            aspiration = e_neighbor < best_local  # 全体ベスト更新は tabu 無視
            if is_tabu and not aspiration:
                continue
            if (not have) or de < best_de:
                best_de = de
                best_j = j
                have = True
        if best_j < 0:
            # 全近傍 tabu → tabu 無視で最良へ(mts_numba.py と同じく再評価)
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
        tenure = np.random.randint(lo, hi + 1)  # randint(lo, hi) 包含
        tabu_until[best_j] = step + tenure
        if e_cur < best_local:
            best_local = e_cur

        # note_energy(e_cur)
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


# --- greedy シード(best-of-M) ---------------------------------------------

@njit(cache=True)
def _seed_greedy(n):
    """ランダム開始から 1 pass の貪欲降下シードを 1 本生成。

    返り値 (s, e, flips): s=int8 列, e=energy, flips=評価/受理 flip 数
    (生成コスト記録; TTS には含めない)。mts_numba._seed_greedy と同一ロジック。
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
def seed_best_of_m(n, M):
    """best-of-M: M 回独立に greedy シード生成、最低 energy の 1 本を返す。

    返り値 (best_s, best_e, total_flips)。total_flips = M 本ぶん生成 flip 合計。
    """
    if M < 1:
        M = 1
    best_s = np.empty(n, dtype=np.int8)
    best_e = -1
    total_flips = 0
    have = False
    for _ in range(M):
        s, e, fl = _seed_greedy(n)
        total_flips += fl
        if (not have) or e < best_e:
            best_e = e
            for b in range(n):
                best_s[b] = s[b]
            have = True
    return best_s, best_e, total_flips


# --- MTS 外側 memetic ループ(njit) ----------------------------------------

@njit(cache=True)
def run_mts_core(n, e_star, seed_kind, K, p_comb, p_mut, tournament,
                 tenure_mode, xover_mode, budget, M):
    """1 回の MTS run(仕様書 §1.2 外側 memetic ループ)。

    seed_kind == SEED_RANDOM: 各個体を独立ランダム(ベースライン)。
    seed_kind == SEED_GREEDY: best-of-M greedy シードを 1 本生成し K 個体に複製
      (論文「single best を K=100 複製」と対称)。

    返り値:
      (reached, evals_to_opt, steps_to_opt, best_energy, total_evals,
       total_steps, seed_energy, seed_flips)
    seed_energy/seed_flips: 注入シードの energy と生成 flip(random では -1/0)。
    evals_to_opt は reached のとき E* 初到達評価数、未到達なら total。
    """
    total = 0
    steps = 0
    reached = False
    evals_to_opt = -1
    steps_to_opt = -1
    best_energy = -1  # sentinel: <0 == 未設定

    pop = np.empty((K, n), dtype=np.int8)
    pop_e = np.empty(K, dtype=np.int64)

    # --- 初期シード生成 ---
    seed_energy = -1
    seed_flips = 0
    use_injected = (seed_kind == SEED_GREEDY)
    injected = np.empty(n, dtype=np.int8)
    if use_injected:
        injected, seed_energy, seed_flips = seed_best_of_m(n, M)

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
         best_energy) = tabu_search(
            s, c, e_star, tenure_mode, total, steps, budget,
            reached, evals_to_opt, steps_to_opt, best_energy)
        pop[idx, :] = s
        pop_e[idx] = e
        if reached or total >= budget:
            if not reached:
                evals_to_opt = total
                steps_to_opt = steps
            return (reached, evals_to_opt, steps_to_opt, best_energy,
                    total, steps, seed_energy, seed_flips)

    # s* = 集団 best energy
    s_star_e = pop_e[0]
    for idx in range(1, K):
        if pop_e[idx] < s_star_e:
            s_star_e = pop_e[idx]

    child = np.empty(n, dtype=np.int8)
    while True:
        if np.random.random() < p_comb:
            # トーナメント親選択(size = tournament)で 2 個体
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
            if xover_mode == XOVER_UNIFORM:
                # 一様交叉(git_labs GA.c): 各ビット独立に親選択
                for b in range(n):
                    if np.random.random() < 0.5:
                        child[b] = pop[besti, b]
                    else:
                        child[b] = pop[bestj, b]
            else:
                # 単点交叉(仕様書/JPMorgan): cut in [1, n-1]
                cut = np.random.randint(1, n)  # randint(1, n-1) 包含
                for b in range(n):
                    if b < cut:
                        child[b] = pop[besti, b]
                    else:
                        child[b] = pop[bestj, b]
        else:
            # 集団から一様ランダム個体のコピー
            r0 = np.random.randint(0, K)
            for b in range(n):
                child[b] = pop[r0, b]

        # mutate: 各ビット独立 p_mut で flip
        for b in range(n):
            if np.random.random() < p_mut:
                child[b] = -child[b]

        s = child.copy()
        c = autocorr(s)
        (e_child, total, steps, reached, evals_to_opt, steps_to_opt,
         best_energy) = tabu_search(
            s, c, e_star, tenure_mode, total, steps, budget,
            reached, evals_to_opt, steps_to_opt, best_energy)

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
        steps_to_opt = steps
    return (reached, evals_to_opt, steps_to_opt, best_energy,
            total, steps, seed_energy, seed_flips)


# --- 並列ドライバ -----------------------------------------------------------

@njit(parallel=True, cache=True)
def run_many(n, e_star, seeds, seed_kind, K, p_comb, p_mut, tournament,
             tenure_mode, xover_mode, budget, M):
    """seeds 配列の各 seed で独立 run。prange で並列。

    返り値 8 配列:
      reached(bool), evals_to_opt(int64), steps_to_opt(int64),
      best_energy(int64), total_evals(int64), total_steps(int64),
      seed_energy(int64), seed_flips(int64)。
    """
    m = seeds.shape[0]
    reached = np.zeros(m, dtype=np.bool_)
    evals = np.zeros(m, dtype=np.int64)
    steps_arr = np.zeros(m, dtype=np.int64)
    best = np.zeros(m, dtype=np.int64)
    totals = np.zeros(m, dtype=np.int64)
    tot_steps = np.zeros(m, dtype=np.int64)
    seed_e = np.zeros(m, dtype=np.int64)
    seed_fl = np.zeros(m, dtype=np.int64)
    for i in prange(m):
        np.random.seed(seeds[i])
        (r, ev, st, be, tt, sp, se, sf) = run_mts_core(
            n, e_star, seed_kind, K, p_comb, p_mut, tournament,
            tenure_mode, xover_mode, budget, M)
        reached[i] = r
        evals[i] = ev
        steps_arr[i] = st
        best[i] = be
        totals[i] = tt
        tot_steps[i] = sp
        seed_e[i] = se
        seed_fl[i] = sf
    return reached, evals, steps_arr, best, totals, tot_steps, seed_e, seed_fl


# --- greedy シードを replicate ごとに 1 本生成(bench 用) -------------------

@njit(parallel=True, cache=True)
def gen_seeds_per_replicate(n, M, gen_seeds):
    """replicate ごとに best-of-M greedy シードを 1 本生成(論文 shot-set→best 対称)。

    gen_seeds[r] は replicate r 用の RNG seed。返り値:
      injected[R, n] (int8), seed_e[R] (int64), seed_fl[R] (int64)
    """
    R = gen_seeds.shape[0]
    injected = np.empty((R, n), dtype=np.int8)
    seed_e = np.zeros(R, dtype=np.int64)
    seed_fl = np.zeros(R, dtype=np.int64)
    for r in prange(R):
        np.random.seed(gen_seeds[r])
        s, e, fl = seed_best_of_m(n, M)
        for b in range(n):
            injected[r, b] = s[b]
        seed_e[r] = e
        seed_fl[r] = fl
    return injected, seed_e, seed_fl


# --- 注入版 MTS(集団を外から渡す; bench で seed を replicate 内共有) -------

@njit(cache=True)
def run_mts_core_inject(n, e_star, init_pop, K, p_comb, p_mut, tournament,
                        tenure_mode, xover_mode, budget):
    """run_mts_core と同一 MTS だが初期集団を外から渡す版。

    init_pop[K, n] (int8): 初期集団(greedy 注入では全行が同一シード=K 複製、
    random では呼び出し側で各行独立ランダムを用意)。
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
         best_energy) = tabu_search(
            s, c, e_star, tenure_mode, total, steps, budget,
            reached, evals_to_opt, steps_to_opt, best_energy)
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
            if xover_mode == XOVER_UNIFORM:
                for b in range(n):
                    if np.random.random() < 0.5:
                        child[b] = pop[besti, b]
                    else:
                        child[b] = pop[bestj, b]
            else:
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
         best_energy) = tabu_search(
            s, c, e_star, tenure_mode, total, steps, budget,
            reached, evals_to_opt, steps_to_opt, best_energy)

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
                    tenure_mode, xover_mode, budget):
    """各 run の初期集団を組み立てて run_mts_core_inject を独立実行。

    run_seeds[i]: run i の MTS 内部 RNG seed。
    injected_per_run[i, n] (int8): run i に注入する同一シード(K 複製の 1 本)。
      use_inject==False のとき各個体を独立ランダムで埋める(乱数は MTS RNG から
      引くので run_mts_core と統計同等)。
    返り値 6 配列:
      reached, evals(eval-TTS), steps(step-TTS), best, totals_eval, tot_steps
    """
    m = run_seeds.shape[0]
    reached = np.zeros(m, dtype=np.bool_)
    evals = np.zeros(m, dtype=np.int64)
    steps_arr = np.zeros(m, dtype=np.int64)
    best = np.zeros(m, dtype=np.int64)
    totals = np.zeros(m, dtype=np.int64)
    tot_steps = np.zeros(m, dtype=np.int64)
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
            tenure_mode, xover_mode, budget)
        reached[i] = r
        evals[i] = ev
        steps_arr[i] = st
        best[i] = be
        totals[i] = tt
        tot_steps[i] = sp
    return reached, evals, steps_arr, best, totals, tot_steps


# --- 便利ラッパ(非並列、単発) ---------------------------------------------

def run_mts_one(n, e_star, seed, seed_kind=SEED_RANDOM, K=100, p_comb=0.9,
                p_mut=None, tournament=2, tenure_mode=TENURE_JPMORGAN,
                xover_mode=XOVER_ONEPOINT, budget=10 ** 9, M=100):
    """1 run の Python ラッパ。p_mut=None なら 1/n。"""
    if p_mut is None:
        p_mut = 1.0 / n
    np.random.seed(seed)
    (r, ev, st, be, tt, sp, se, sf) = run_mts_core(
        n, e_star, seed_kind, K, p_comb, p_mut, tournament,
        tenure_mode, xover_mode, budget, M)
    return {"n": n, "reached": bool(r), "evals_to_opt": int(ev),
            "steps_to_opt": int(st), "best_energy": int(be),
            "total_evals": int(tt), "total_steps": int(sp),
            "seed_energy": int(se), "seed_flips": int(sf)}


if __name__ == "__main__":
    import sys
    import time
    from labs_optima import estar as _estar

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 13
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    tmode = int(sys.argv[3]) if len(sys.argv) > 3 else TENURE_JPMORGAN
    es = _estar(n)
    # warmup compile
    _ = run_mts_one(8, _estar(8), 0, budget=200000)
    t0 = time.time()
    res = run_mts_one(n, es, seed, tenure_mode=tmode, budget=5_000_000)
    dt = time.time() - t0
    print(f"N={n} E*={es} tenure_mode={tmode} reached={res['reached']} "
          f"TTS={res['evals_to_opt']} steps={res['steps_to_opt']} "
          f"best={res['best_energy']} total_evals={res['total_evals']} "
          f"time={dt:.2f}s")
