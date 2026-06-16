"""強古典ベースライン MTS の κ 計測ドライバ(mts_strong.py)。

目的: 仕様書 results/labs_strong_baseline_spec_20260611.md の追試。
  (1) tenure を JPMorgan 係数(0.10/0.12·maxIter)に揃えた強ベースライン上で
      κ を測り、Kipu の弱 tenure(M/50–M/10)で κ がどう劣化するか比較。
  (2) その強ベースライン上で greedy シード注入の Δκ を測る(C0/C1 と同じ統制が
      strong 上で取れるか)。

条件: {random-init, greedy-seeded} × {tenure=JPMorgan, tenure=Kipu} の 4 通り。
  --init   {random, greedy}
  --tenure {jpmorgan, kipu}

二段統計(bench_seed_ablation.py と同形式):
  replicate r × seed s。run i は replicate r=i//S に属する。
  greedy 注入は replicate ごとに best-of-M シードを 1 本生成し、その replicate の
  S 個の MTS run すべてに同一シードを K 複製注入(論文「single best を K 複製」と
  対称)。replicate ごとに seed median → replicate 中央値の Q0.50(median-of-
  medians)を点として log-linear fit、κ=exp(β)。

カウント規約: eval-TTS = 近傍評価数、step-TTS = tabu ステップ数。両単位で κ。
seed 生成コストは TTS に含めない(生成 flip 数は別途記録)。

JSON 出力は seedabl_*.json 互換(rows / rep_medians_eval / rep_medians_step /
fit_eval / fit_step)。per-N 逐次保存(os.replace)で kill 耐性。

実行例:
  python bench_strong_kappa.py --init random   --tenure jpmorgan \
      --ns 27,29,31,33,35,37 --replicate 50 --seed 50 --budget 50000000 \
      --out strong_random_jpm.json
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
import mts_strong as ms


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


TENURE_MAP = {"jpmorgan": ms.TENURE_JPMORGAN, "kipu": ms.TENURE_KIPU}


def warmup(tenure_mode):
    """両コード経路(inject True/False, seed 生成)を JIT compile。"""
    n8 = 8
    es8 = estar(n8)
    rs = np.array([0, 1], dtype=np.int64)
    inj = np.zeros((2, n8), dtype=np.int8)
    ms.run_many_inject(n8, es8, rs, inj, False, 100, 0.9, 1.0 / n8, 2,
                       tenure_mode, ms.XOVER_ONEPOINT, 200000)
    ms.run_many_inject(n8, es8, rs, inj, True, 100, 0.9, 1.0 / n8, 2,
                       tenure_mode, ms.XOVER_ONEPOINT, 200000)
    gs = np.array([0, 1], dtype=np.int64)
    ms.gen_seeds_per_replicate(n8, 4, gs)


def run_cond(args):
    init = args.init            # "random" | "greedy"
    tenure_mode = TENURE_MAP[args.tenure]
    use_inject = (init == "greedy")
    ns = [int(x) for x in args.ns.split(",")]
    R = args.replicate
    S = args.seed
    xover = ms.XOVER_ONEPOINT
    rows: Dict[int, Dict] = {}

    cond_tag = f"{init}-{args.tenure}"
    print(f"=== strong MTS  init={init}  tenure={args.tenure} "
          f"(mode={tenure_mode}, M={args.M}, R={R}, S={S}) ===", flush=True)
    print(f"{'N':>3} {'E*':>5} {'Q50eval':>14} {'Q50step':>11} {'reach%':>7} "
          f"{'seedMF':>7} {'sec':>8}", flush=True)
    t_start = time.time()

    for n in ns:
        es = estar(n)
        pmut = 1.0 / n
        t0 = time.time()

        # --- per-replicate greedy seed 生成(greedy のみ)---
        if use_inject:
            gen_seeds = np.array(
                [n * 5_000_000 + 700_000 + r for r in range(R)],
                dtype=np.int64)
            injected, seed_e_arr, seed_fl_arr = ms.gen_seeds_per_replicate(
                n, args.M, gen_seeds)
        else:
            injected = np.zeros((R, n), dtype=np.int8)
            seed_e_arr = np.full(R, -1, dtype=np.int64)
            seed_fl_arr = np.zeros(R, dtype=np.int64)

        # --- 全 R*S run; run i は replicate r=i//S。run_seeds は全条件共通式 ---
        run_seeds = np.array(
            [n * 10_000_000 + r * 100_000 + s
             for r in range(R) for s in range(S)],
            dtype=np.int64)

        if use_inject:
            inj_per_run = np.empty((R * S, n), dtype=np.int8)
            for r in range(R):
                for s in range(S):
                    inj_per_run[r * S + s, :] = injected[r, :]
        else:
            inj_per_run = np.zeros((R * S, n), dtype=np.int8)

        (reached, evals, steps_arr, best, totals, tot_steps) = \
            ms.run_many_inject(
                n, es, run_seeds, inj_per_run, use_inject,
                100, 0.9, pmut, 2, tenure_mode, xover, args.budget)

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
        if use_inject:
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
        print(f"{n:>3} {es:>5} {q_eval:>14.0f} {q_step:>11.0f} "
              f"{reach_pct:>6.1f}% {seed_mf_med:>7.3f} {dt:>8.1f}", flush=True)

        # per-N 逐次保存(kill 耐性; os.replace アトミック)
        if args.out:
            partial = {
                "cond": cond_tag, "init": init, "tenure": args.tenure,
                "tenure_mode": int(tenure_mode), "use_inject": use_inject,
                "xover": "onepoint",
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

    print(f"\n[{cond_tag}] eval-TTS  kappa={k_e:.4f} R^2={r2_e:.4f}", flush=True)
    print(f"[{cond_tag}] step-TTS  kappa={k_s:.4f} R^2={r2_s:.4f}", flush=True)
    print(f"wall {total:.0f}s", flush=True)

    out = {
        "cond": cond_tag, "init": init, "tenure": args.tenure,
        "tenure_mode": int(tenure_mode), "use_inject": use_inject,
        "xover": "onepoint",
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
    ap.add_argument("--init", choices=["random", "greedy"], default="random")
    ap.add_argument("--tenure", choices=["jpmorgan", "kipu"],
                    default="jpmorgan")
    ap.add_argument("--ns", type=str,
                    default="27,28,29,30,31,32,33,34,35,36,37")
    ap.add_argument("--replicate", type=int, default=50)
    ap.add_argument("--seed", type=int, default=50)
    ap.add_argument("--q", type=float, default=0.50)
    ap.add_argument("--budget", type=int, default=50_000_000)
    ap.add_argument("--M", type=int, default=100,
                    help="greedy best-of-M シード本数")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    tenure_mode = TENURE_MAP[args.tenure]
    t_w = time.time()
    warmup(tenure_mode)
    print(f"[warmup/JIT {time.time() - t_w:.1f}s]", flush=True)
    run_cond(args)


if __name__ == "__main__":
    main()
