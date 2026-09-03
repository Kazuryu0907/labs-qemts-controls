"""DCQO 量子シード注入 vs エネルギー一致古典シード注入(攻撃計画 M2 / 本計測)。

arXiv:2511.04553 の QE-MTS は「DCQO 量子シードを K=100 複製して MTS に注入すると
TTS が改善」と主張。本ドライバは 2 条件を同一 MTS harness(mts_numba.run_many_inject)
で対決させ、量子シードに『エネルギー以外の構造的価値』があるかを直接テストする:

  - cond=QD (quantum, DCQO): dcqo_sim.py が生成した本物の DCQO シード(replicate r
    ごとに 1 本)を読み、その s_r を K=100 複製して注入。replicate 内の S 個の MTS
    run で同一シードを共有(bench_seed_ablation.py の C1/C2 と完全に同じ注入機構)。
  - cond=EM (energy-matched classical): 同じ JSON から replicate r のシード**エネル
    ギー E_r だけ**を読み、古典 SA を「E_r 以下に最初に到達した瞬間に停止」させて
    シードを作り、同じく K=100 複製で注入。これで E は厳密一致し、構造だけが量子 vs
    古典で異なる。

二段統計・カウント規約・出力 JSON 形式は bench_seed_ablation.py と完全互換:
  replicate r × seed s、replicate ごとに S 個の median を取り、replicate 中央値の
  Q0.50 を点として log-linear fit。eval-TTS(N×steps)と step-TTS の両単位で kappa。

シード生成コストは TTS に含めない(論文と同じ seed-cost 不算入)。生成 flip 数は
別途記録する。

実行例:
  python bench_dcqo_inject.py --cond QD --ns 27,28,...,37 --replicate 50 --seed 50 \
      --budget 50000000 --seeds_pattern dcqo_seeds_n{n}.json --out cond_QD.json
  python bench_dcqo_inject.py --cond EM --ns 27,28,...,37 --replicate 50 --seed 50 \
      --budget 50000000 --seeds_pattern dcqo_seeds_n{n}.json --out cond_EM.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
from numba import njit, prange

from labs_core import LABSState, autocorrelations, energy as py_energy
from labs_optima import estar, fstar
import mts_numba as mn


# ===========================================================================
# energy-matched 古典シード生成(target-energy 停止 SA)。
# mts_numba の _seed_sa を参考にした target-energy 停止版を**新規追加**。
# 既存関数は一切変更しない。njit 内でのみ使う。
# ===========================================================================

# EM seed の到達ステータス
EM_REACHED = 0   # target energy <= E_r に到達して停止
EM_FALLBACK = 1  # 上限 flip まで到達せず、最良到達系列を使用


@njit(cache=True)
def _seed_sa_to_target(n, e_target, max_flips):
    """LABS energy 上の単純 SA を走らせ、energy が e_target 以下に最初に達した
    時点の系列(その瞬間の s)を返す。

    - 1-flip 近傍, 幾何冷却 T0->Tend, increment 評価(delta_flip)。mts_numba._seed_sa
      と同一の冷却・受理ロジックだが「best-so-far」ではなく「e <= e_target に最初に
      到達した瞬間の現在系列」を返す(E_r を下回りすぎない、最初の到達点)。
    - 到達できなければ(max_flips まで)best-so-far 系列を返す(fallback)。

    返り値 (out_s, out_e, flips, status):
      status == EM_REACHED  : out_e <= e_target で停止(out_e は最初の到達点)
      status == EM_FALLBACK : 未到達, out_s/out_e は best-so-far
    """
    s = np.empty(n, dtype=np.int8)
    for b in range(n):
        s[b] = 1 if np.random.random() < 0.5 else -1
    c = mn.autocorr(s)
    e = mn.energy_from_c(c)

    # 初期系列がすでに target 以下なら(まず無いが)即停止。
    if e <= e_target:
        return s.copy(), e, 0, EM_REACHED

    best_s = s.copy()
    best_e = e

    t0 = float(n)
    tend = 0.01
    if max_flips < 1:
        max_flips = 1
    ratio = (tend / t0) ** (1.0 / max_flips)
    temp = t0
    flips = 0
    for _ in range(max_flips):
        j = np.random.randint(0, n)
        de = mn.delta_flip(s, c, j)
        flips += 1
        accept = False
        if de <= 0:
            accept = True
        else:
            if np.random.random() < np.exp(-de / temp):
                accept = True
        if accept:
            mn.apply_flip(s, c, j)
            e += de
            if e < best_e:
                best_e = e
                for b in range(n):
                    best_s[b] = s[b]
            # 受理後にだけ energy が変わる。最初に target 以下へ達した瞬間に
            # その現在系列をそのまま返す(E_r を下回りすぎない最初の到達点)。
            if e <= e_target:
                return s.copy(), e, flips, EM_REACHED
        temp *= ratio
    # 未到達: best-so-far を返す
    return best_s, best_e, flips, EM_FALLBACK


@njit(parallel=True, cache=True)
def gen_em_seeds_per_replicate(n, e_targets, max_flips, gen_seeds):
    """replicate ごとに energy-matched 古典シードを 1 本生成。

    e_targets[r]: replicate r の目標エネルギー(= DCQO シードの E_r)。
    gen_seeds[r]: replicate r 用の独立 RNG seed。
    返り値:
      injected[R, n] (int8), seed_e[R] (int64), seed_fl[R] (int64),
      status[R] (int64)   # EM_REACHED / EM_FALLBACK
    """
    R = gen_seeds.shape[0]
    injected = np.empty((R, n), dtype=np.int8)
    seed_e = np.zeros(R, dtype=np.int64)
    seed_fl = np.zeros(R, dtype=np.int64)
    status = np.zeros(R, dtype=np.int64)
    for r in prange(R):
        np.random.seed(gen_seeds[r])
        s, e, fl, st = _seed_sa_to_target(n, e_targets[r], max_flips)
        for b in range(n):
            injected[r, b] = s[b]
        seed_e[r] = e
        seed_fl[r] = fl
        status[r] = st
    return injected, seed_e, seed_fl, status


# ===========================================================================
# 統計ヘルパ(bench_seed_ablation.py と同一)
# ===========================================================================


def median(xs) -> float:
    ys = sorted(xs)
    m = len(ys)
    if m == 0:
        return float("nan")
    return ys[m // 2] if m % 2 else 0.5 * (ys[m // 2 - 1] + ys[m // 2])


def quantile(xs, q) -> float:
    ys = sorted(xs)
    m = len(ys)
    if m == 0:
        return float("nan")
    idx = int(q * (m - 1) + 0.5)
    if idx >= m:
        idx = m - 1
    return ys[idx]


def loglinear_fit(ns: List[int], ys_med: List[float]):
    # log-linear fit には >=2 点かつ全点 >0 が必要。小 N で TTS=0(注入シードが
    # 即 E* に到達)や 1 点のみのときは fit 不能 → nan を返す(本計測は N>=27 帯で
    # q>0 なので問題なし。スモーク/単 N でのクラッシュ回避)。
    if len(ns) < 2 or any(v <= 0 for v in ys_med):
        return float("nan"), float("nan"), float("nan"), float("nan")
    xs = [float(n) for n in ns]
    ys = [math.log(v) for v in ys_med]
    k = len(xs)
    mx = sum(xs) / k
    my = sum(ys) / k
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return a, b, math.exp(b), r2


# ===========================================================================
# DCQO シード読み込み
# ===========================================================================


def load_dcqo_seeds(path: str, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """dcqo_sim.py の出力 JSON から replicate ごとのシード列とエネルギーを読む。

    返り値:
      seed_spins[R, n] (int8): replicate r のシード s_r(seed_spins ±1)
      seed_energy[R] (int64): replicate r のシードエネルギー E_r
    R = JSON 内の seeds 本数(replicate 順にソート)。
    """
    with open(path) as f:
        d = json.load(f)
    if int(d["n"]) != n:
        raise ValueError(
            f"seeds file N mismatch: requested N={n} but {path} has "
            f"N={d['n']}")
    seeds = sorted(d["seeds"], key=lambda r: r["replicate"])
    R = len(seeds)
    spins = np.empty((R, n), dtype=np.int8)
    energies = np.empty(R, dtype=np.int64)
    for r, s in enumerate(seeds):
        sp = s["seed_spins"]
        if len(sp) != n:
            raise ValueError(
                f"seed_spins length {len(sp)} != N={n} in {path} rep {r}")
        spins[r, :] = np.array(sp, dtype=np.int8)
        energies[r] = int(s["seed_energy"])
    return spins, energies


def warmup():
    """JIT warmup: 両 code path + EM seed gen を 1 度だけ走らせる。"""
    n8 = 8
    es8 = estar(n8)
    rs = np.array([0, 1], dtype=np.int64)
    inj = np.zeros((2, n8), dtype=np.int8)
    mn.run_many_inject(n8, es8, rs, inj, True, 100, 0.9, 1.0 / n8, 2,
                       50, 10, 200000)
    # EM seed gen warmup(target を緩く設定して即停止 or fallback どちらも踏む)
    et_easy = np.array([n8 * n8, n8 * n8], dtype=np.int64)
    et_hard = np.array([0, 0], dtype=np.int64)
    gs = np.array([1, 2], dtype=np.int64)
    gen_em_seeds_per_replicate(n8, et_easy, n8 * 1000, gs)
    gen_em_seeds_per_replicate(n8, et_hard, n8 * 1000, gs)


# ===========================================================================
# 1 条件の実行
# ===========================================================================


def run_cond(args):
    cond = args.cond  # "QD" or "EM"
    ns = [int(x) for x in args.ns.split(",")]
    R = args.replicate
    S = args.seed
    rows: Dict[int, Dict] = {}

    print(f"=== condition {cond} (replicate={R}, seed={S}, "
          f"budget={args.budget}) ===", flush=True)
    print(f"{'N':>3} {'E*':>5} {'Q50eval':>14} {'Q50step':>11} {'reach%':>7} "
          f"{'seedE_med':>9} {'seedMF':>7} {'fbk':>4} {'sec':>8}", flush=True)
    t_start = time.time()

    for n in ns:
        es = estar(n)
        if es is None:
            raise ValueError(f"E*(N={n}) unknown (N>66). cannot measure TTS.")
        pmut = 1.0 / n
        t0 = time.time()

        seeds_path = args.seeds_pattern.format(n=n)

        # --- replicate ごとの注入シードを準備 ---
        spins, dcqo_e = load_dcqo_seeds(seeds_path, n)
        n_avail = spins.shape[0]
        if n_avail < R:
            raise ValueError(
                f"N={n}: seeds file has {n_avail} replicates < requested "
                f"replicate={R} ({seeds_path})")

        em_status = None
        em_fallback_count = 0
        verify_mismatch = []
        if cond == "QD":
            # 量子シードをそのまま注入。replicate r の s_r を K 複製。
            injected = spins[:R, :].copy()
            seed_e_arr = dcqo_e[:R].copy()
            seed_fl_arr = np.zeros(R, dtype=np.int64)  # 生成 flip は QD では N/A
            # 検算: bit 列(seed_spins)から labs_core で energy 再計算 == JSON 値
            for r in range(R):
                e_recalc = py_energy([int(x) for x in injected[r]])
                if e_recalc != int(seed_e_arr[r]):
                    verify_mismatch.append(
                        (r, e_recalc, int(seed_e_arr[r])))
        elif cond == "EM":
            # energy-matched 古典シードを生成(target = DCQO の E_r)。
            # RNG は replicate ごとに独立(指示の式)。
            gen_seeds = np.array(
                [n * 5_000_000 + 800_000 + r for r in range(R)],
                dtype=np.int64)
            max_flips = n * 1_000_000
            (injected, seed_e_arr, seed_fl_arr,
             em_status) = gen_em_seeds_per_replicate(
                n, dcqo_e[:R].copy(), max_flips, gen_seeds)
            em_fallback_count = int((em_status == EM_FALLBACK).sum())
            # 達成エネルギーの検算(bit 列から再計算 == njit 報告値)
            for r in range(R):
                e_recalc = py_energy([int(x) for x in injected[r]])
                if e_recalc != int(seed_e_arr[r]):
                    verify_mismatch.append(
                        (r, e_recalc, int(seed_e_arr[r])))
        else:
            raise ValueError(f"unknown cond {cond}")

        if verify_mismatch:
            raise AssertionError(
                f"N={n} {cond}: seed energy 検算不一致 "
                f"(rep, recalc, reported): {verify_mismatch[:5]}")

        # --- R*S MTS run。run i は replicate r=i//S に属す。 ---
        # run_seeds は bench_seed_ablation.py と同一式(共通乱数を維持)。
        run_seeds = np.array(
            [n * 10_000_000 + r * 100_000 + s
             for r in range(R) for s in range(S)],
            dtype=np.int64)
        # injected_per_run[i] = injected[i//S](replicate 内で共有 = K 複製)
        inj_per_run = np.empty((R * S, n), dtype=np.int8)
        for r in range(R):
            for s in range(S):
                inj_per_run[r * S + s, :] = injected[r, :]

        # --- replicate チャンク実行 + 周期 progress(print のみの変更) ---
        # run_seeds/inj_per_run は run ごとに独立なのでチャンク分割は bit-exact
        # (run_many_inject は prange(m) で各 run を run_seeds[i] から初期化する)。
        CH_REPL = 5  # 進捗行 = R/CH_REPL 本/条件/N
        m_total = R * S
        reached = np.zeros(m_total, dtype=np.bool_)
        evals = np.zeros(m_total, dtype=np.int64)
        steps_arr = np.zeros(m_total, dtype=np.int64)
        best = np.zeros(m_total, dtype=np.int64)
        totals = np.zeros(m_total, dtype=np.int64)
        for r0 in range(0, R, CH_REPL):
            r1 = min(r0 + CH_REPL, R)
            lo, hi = r0 * S, r1 * S
            (reached[lo:hi], evals[lo:hi], steps_arr[lo:hi],
             best[lo:hi], totals[lo:hi], _d) = mn.run_many_inject(
                n, es, run_seeds[lo:hi], inj_per_run[lo:hi], True,
                100, 0.9, pmut, 2, 50, 10, args.budget)
            _el = time.time() - t0
            _eta = _el / hi * (m_total - hi)
            print(f"  [progress N={n} {cond}] runs {hi}/{m_total} "
                  f"({100.0 * hi / m_total:.0f}%)  reach so far "
                  f"{100.0 * reached[:hi].mean():.1f}%  elapsed={_el:.0f}s  "
                  f"ETA={_eta:.0f}s", flush=True)

        ev = evals.reshape(R, S)
        stp = steps_arr.reshape(R, S)
        rc = reached.reshape(R, S)

        rep_meds_eval = []
        rep_meds_step = []
        rep_reach = []
        for r in range(R):
            rep_meds_eval.append(median([float(x) for x in ev[r]]))
            rep_meds_step.append(median([float(x) for x in stp[r]]))
            rep_reach.append(float(rc[r].mean()))

        q_eval = quantile(rep_meds_eval, args.q)
        q_step = quantile(rep_meds_step, args.q)
        reach_pct = 100.0 * float(reached.mean())

        seed_e_list = [int(x) for x in seed_e_arr]
        fstar_n = fstar(n)
        rel_excess = [(e - es) / es for e in seed_e_list if e > 0]
        seed_mf = [(n * n) / (2.0 * e) for e in seed_e_list if e > 0]
        seed_mf_med = median(seed_mf) if seed_mf else float("nan")
        seed_rel_med = median(rel_excess) if rel_excess else float("nan")
        seed_e_med = median([float(e) for e in seed_e_list])

        dt = time.time() - t0
        rows[n] = {
            "n": n, "e_star": es, "fstar": fstar_n,
            "q_eval": q_eval, "q_step": q_step, "q": args.q,
            "replicate": R, "seed": S, "total_runs": R * S,
            "reach_pct": reach_pct,
            "rep_medians_eval": rep_meds_eval,
            "rep_medians_step": rep_meds_step,
            "rep_reach": rep_reach,
            "seed_energy": seed_e_list,
            "seed_flips": [int(x) for x in seed_fl_arr],
            "seed_mf_median": seed_mf_med,
            "seed_rel_excess_median": seed_rel_med,
            "best_energy_min": int(best.min()),
            "seeds_file": seeds_path,
            "n_avail_replicates": int(n_avail),
            "sec": round(dt, 2),
        }
        if cond == "QD":
            # JSON の E_r(読み込んだ DCQO エネルギー)を別途残す
            rows[n]["dcqo_seed_energy"] = [int(x) for x in dcqo_e[:R]]
        if cond == "EM":
            rows[n]["em_target_energy"] = [int(x) for x in dcqo_e[:R]]
            rows[n]["em_status"] = [int(x) for x in em_status]
            rows[n]["em_fallback_count"] = em_fallback_count
        print(f"{n:>3} {es:>5} {q_eval:>14.0f} {q_step:>11.0f} "
              f"{reach_pct:>6.1f}% {seed_e_med:>9.1f} {seed_mf_med:>7.3f} "
              f"{em_fallback_count:>4} {dt:>8.1f}", flush=True)

        # per-N 逐次保存(kill されても rep_medians を失わないため)
        if args.out:
            partial = {
                "cond": cond, "use_inject": True,
                "config": vars(args), "rows": rows, "partial": True,
            }
            tmp = args.out + ".tmp"
            with open(tmp, "w") as f:
                json.dump(partial, f, indent=2)
            os.replace(tmp, args.out)

    nsk = sorted(rows)
    ys_eval = [rows[n]["q_eval"] for n in nsk]
    ys_step = [rows[n]["q_step"] for n in nsk]
    a_e, b_e, k_e, r2_e = loglinear_fit(nsk, ys_eval)
    a_s, b_s, k_s, r2_s = loglinear_fit(nsk, ys_step)
    total = time.time() - t_start

    print(f"\n[{cond}] eval-TTS  kappa={k_e:.4f} R^2={r2_e:.4f}", flush=True)
    print(f"[{cond}] step-TTS  kappa={k_s:.4f} R^2={r2_s:.4f}", flush=True)
    print(f"wall {total:.0f}s", flush=True)

    out = {
        "cond": cond, "use_inject": True,
        "config": vars(args), "rows": rows,
        "fit_eval": {"a": a_e, "b": b_e, "kappa": k_e, "r2": r2_e},
        "fit_step": {"a": a_s, "b": b_s, "kappa": k_s, "r2": r2_s},
        "wall_sec": total,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=["QD", "EM"], required=True)
    ap.add_argument("--ns", type=str,
                    default="27,28,29,30,31,32,33,34,35,36,37")
    ap.add_argument("--replicate", type=int, default=50)
    ap.add_argument("--seed", type=int, default=50)
    ap.add_argument("--q", type=float, default=0.50)
    ap.add_argument("--budget", type=int, default=50_000_000)
    ap.add_argument("--seeds_pattern", type=str,
                    default="dcqo_seeds_n{n}.json",
                    help="N ごとのシード JSON パス。{n} が N に置換される。")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t_w = time.time()
    warmup()
    print(f"[warmup/JIT {time.time() - t_w:.1f}s]", flush=True)
    run_cond(args)


if __name__ == "__main__":
    main()
