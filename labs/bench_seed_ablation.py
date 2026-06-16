"""M2 seed-quality -> kappa 対称アブレーション(攻撃計画 M2)。

arXiv:2511.04553 は「量子 best シードを K=100 複製して MTS に注入すると TTS
scaling が kappa=1.37->1.24 に改善」と主張。本検証: 同じ kappa 圧縮が古典の
良いシード(greedy / SA best-of-M)でも起きるか。起きれば kappa はシード品質の
関数で量子固有でない。

論文と厳密に対称な注入:
  - replicate r ごとに best-of-M 古典シードを 1 本生成(独立 RNG)。
  - そのシードを K=100 全部に複製して初期集団とする。
  - そのシードを replicate 内の seed(s) 個の MTS run すべてで共有(s は MTS 内部
    の確率性のみ)。

二段統計(reference bench_kappa_numba.py の twostage と同じ): replicate ごとに
seed 個の median を取り、replicate 中央値の Q0.50 を点として log-linear fit。

カウント規約:
  (a) eval-TTS  = 近傍評価数(N x steps; 既存規約)
  (b) step-TTS  = tabu ステップ数
両単位で kappa を出す。

seed 生成コストは TTS に含めない(論文と同じ seed-cost 不算入)。生成 flip 数は
別途記録(後の cost-matching 用)。

実行例:
  python bench_seed_ablation.py --cond C2 --ns 27,...,37 --replicate 50 --seed 50 \
      --budget 50000000 --M 100 --out cond_C2.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List

import numpy as np

from labs_optima import estar, fstar
import mts_numba as mn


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


COND_KIND = {
    "C0": mn.SEED_RANDOM,
    "C1": mn.SEED_GREEDY,
    "C2": mn.SEED_SA,
    # C3: 相異なる greedy シード K 本(複製なし)。kind は記録用に GREEDY を流用するが
    # 注入経路は run_many_pool(複製版 run_many_inject とは別)を使う。
    "C3": mn.SEED_GREEDY,
}


def warmup():
    n8 = 8
    es8 = estar(n8)
    rs = np.array([0, 1], dtype=np.int64)
    inj = np.zeros((2, n8), dtype=np.int8)
    # warmup both code paths
    mn.run_many_inject(n8, es8, rs, inj, False, 100, 0.9, 1.0 / n8, 2,
                       50, 10, 200000)
    mn.run_many_inject(n8, es8, rs, inj, True, 100, 0.9, 1.0 / n8, 2,
                       50, 10, 200000)
    gs = np.array([0, 1], dtype=np.int64)
    mn.gen_seeds_per_replicate(n8, mn.SEED_GREEDY, 4, n8 * 200, gs)
    mn.gen_seeds_per_replicate(n8, mn.SEED_SA, 4, n8 * 200, gs)
    # C3 code path (pool gen + pool run)
    pools, _pe, _pf = mn.gen_pool_per_replicate(n8, 100, gs)
    rep_idx = np.array([0, 0, 1, 1], dtype=np.int64)
    mn.run_many_pool(n8, es8, np.array([0, 1, 2, 3], dtype=np.int64),
                     pools, rep_idx, 100, 0.9, 1.0 / n8, 2, 50, 10, 200000)


def run_cond(args):
    cond = args.cond
    kind = COND_KIND[cond]
    is_pool = (cond == "C3")  # distinct-pool path (run_many_pool)
    use_inject = (cond != "C0") and not is_pool
    ns = [int(x) for x in args.ns.split(",")]
    R = args.replicate
    S = args.seed
    rows: Dict[int, Dict] = {}

    print(f"=== condition {cond} (kind={kind}, inject={use_inject}, "
          f"M={args.M}, sa_steps_mult={args.sa_mult}) ===", flush=True)
    print(f"{'N':>3} {'E*':>5} {'Q50eval':>14} {'Q50step':>11} {'reach%':>7} "
          f"{'seedMF':>7} {'sec':>8}", flush=True)
    t_start = time.time()

    for n in ns:
        es = estar(n)
        pmut = 1.0 / n
        sa_steps = n * args.sa_mult
        t0 = time.time()

        # --- per-replicate seed pool/seed generation ---
        # C3 は K 本の独立 greedy プールを生成(別 RNG ストリーム 900_000)、
        # pool_e は (R, K) で median/best 統計に使う。
        pool_e_arr = None
        if is_pool:
            # C1/C2 の 700_000 とは独立な 900_000 ストリーム
            gen_seeds = np.array(
                [n * 5_000_000 + 900_000 + r for r in range(R)],
                dtype=np.int64)
            pools, pool_e_arr, pool_fl_arr = mn.gen_pool_per_replicate(
                n, 100, gen_seeds)
            # 記録用: seed_e_arr は各 replicate の pool best、seed_fl は生成コスト
            seed_e_arr = np.array(
                [int(pool_e_arr[r].min()) for r in range(R)], dtype=np.int64)
            seed_fl_arr = pool_fl_arr
        elif use_inject:
            # gen seed RNG per replicate, unique per (n, r)
            gen_seeds = np.array(
                [n * 5_000_000 + 700_000 + r for r in range(R)],
                dtype=np.int64)
            injected, seed_e_arr, seed_fl_arr = mn.gen_seeds_per_replicate(
                n, kind, args.M, sa_steps, gen_seeds)
        else:
            injected = np.zeros((R, n), dtype=np.int8)
            seed_e_arr = np.full(R, -1, dtype=np.int64)
            seed_fl_arr = np.zeros(R, dtype=np.int64)

        # --- run all R*S MTS runs; run i belongs to replicate r=i//S ---
        # run_seeds は全条件で同一式(共通乱数を維持)。
        run_seeds = np.array(
            [n * 10_000_000 + r * 100_000 + s
             for r in range(R) for s in range(S)],
            dtype=np.int64)
        if is_pool:
            # rep_idx[i] = i // S; run i の初期集団は pools[rep_idx[i]] の K 本そのまま
            rep_idx = np.array(
                [r for r in range(R) for s in range(S)], dtype=np.int64)
            (reached, evals, steps_arr, best, totals, _d) = mn.run_many_pool(
                n, es, run_seeds, pools, rep_idx,
                100, 0.9, pmut, 2, 50, 10, args.budget)
        else:
            # injected_per_run[i] = injected[i//S]  (shared within replicate)
            if use_inject:
                inj_per_run = np.empty((R * S, n), dtype=np.int8)
                for r in range(R):
                    for s in range(S):
                        inj_per_run[r * S + s, :] = injected[r, :]
            else:
                inj_per_run = np.zeros((R * S, n), dtype=np.int8)

            (reached, evals, steps_arr, best, totals, _d) = mn.run_many_inject(
                n, es, run_seeds, inj_per_run, use_inject,
                100, 0.9, pmut, 2, 50, 10, args.budget)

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

        # seed energy percentile vs E*
        seed_e_list = [int(x) for x in seed_e_arr]
        fstar_n = fstar(n)
        # C3 pool quality 統計: 各 replicate の K 本の median / best を
        # replicate 横断でリスト化。seed_mf は pool median energy から計算。
        pool_energy_median = None
        pool_energy_best = None
        if is_pool:
            pool_energy_median = [median([int(x) for x in pool_e_arr[r]])
                                  for r in range(R)]
            pool_energy_best = [int(pool_e_arr[r].min()) for r in range(R)]
            # merit factor / rel-excess は pool median energy ベース
            rel_excess = [(e - es) / es for e in pool_energy_median if e > 0]
            seed_mf = [(n * n) / (2.0 * e) for e in pool_energy_median
                       if e > 0]
            seed_mf_med = median(seed_mf) if seed_mf else float("nan")
            seed_rel_med = median(rel_excess) if rel_excess else float("nan")
        elif use_inject:
            # normalized excess (E_seed - E*)/E*  and merit factor n^2/(2E)
            rel_excess = [(e - es) / es for e in seed_e_list if e > 0]
            seed_mf = [(n * n) / (2.0 * e) for e in seed_e_list if e > 0]
            seed_mf_med = median(seed_mf) if seed_mf else float("nan")
            seed_rel_med = median(rel_excess) if rel_excess else float("nan")
        else:
            seed_mf_med = float("nan")
            seed_rel_med = float("nan")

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
            "sec": round(dt, 2),
        }
        if is_pool:
            # C3: pool 品質統計(各 replicate の K 本 median/best を横断リスト化)
            rows[n]["pool_energy_median"] = pool_energy_median
            rows[n]["pool_energy_best"] = pool_energy_best
        print(f"{n:>3} {es:>5} {q_eval:>14.0f} {q_step:>11.0f} "
              f"{reach_pct:>6.1f}% {seed_mf_med:>7.3f} {dt:>8.1f}", flush=True)

        # per-N 逐次保存(kill されても rep_medians を失わないため。
        # 2026-06-11 の wide C0 喪失の再発防止)
        if args.out:
            partial = {
                "cond": cond, "kind": int(kind), "use_inject": use_inject,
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
        "cond": cond, "kind": int(kind), "use_inject": use_inject,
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
    ap.add_argument("--cond", choices=["C0", "C1", "C2", "C3"], required=True)
    ap.add_argument("--ns", type=str,
                    default="27,28,29,30,31,32,33,34,35,36,37")
    ap.add_argument("--replicate", type=int, default=50)
    ap.add_argument("--seed", type=int, default=50)
    ap.add_argument("--q", type=float, default=0.50)
    ap.add_argument("--budget", type=int, default=50_000_000)
    ap.add_argument("--M", type=int, default=100)
    ap.add_argument("--sa_mult", type=int, default=200,
                    help="sa_steps = N * sa_mult")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t_w = time.time()
    warmup()
    print(f"[warmup/JIT {time.time() - t_w:.1f}s]", flush=True)
    run_cond(args)


if __name__ == "__main__":
    main()
