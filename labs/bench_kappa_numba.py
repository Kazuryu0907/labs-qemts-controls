"""numba 版 MTS スケーリング指数 κ 測定ドライバ(8 コア prange 並列)。

reference bench_mts_kappa.py の numba 移植。各 N で n_seeds 回の独立 run の
median TTS を点として log-linear fit し κ=exp(b), R² を出す。

単一-median モード(--mode single):
  各 N で seeds 回 run → median TTS。reference の N=27..37/25seeds/budget=3e7 で
  κ=1.4193, R²=0.8684 と統計同等を確認する用。

二段統計モード(--mode twostage):
  各 N で replicate × seed の二段。各 replicate は seed 個の run の median を取り、
  replicate ごとの median を集めて Q_q (median-of-medians, q=0.50 既定) を点とする。

実行例:
  python bench_kappa_numba.py --mode single --nmin 27 --nmax 37 --seeds 25 --budget 30000000
  python bench_kappa_numba.py --mode twostage --ns 27,30,33,37 --replicate 20 --seed 20 --budget 30000000
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, List

import numpy as np

from labs_optima import estar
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


def warmup():
    """JIT compile を本測定の wall に含めないため小 N で予熱。"""
    seeds = np.array([0, 1], dtype=np.int64)
    n8 = 8
    mn.run_many(n8, estar(n8), seeds, mn.SEED_RANDOM, 100, 0.9,
                1.0 / n8, 2, 50, 10, 200000)


def bench_single(args):
    cfg_pmut = None
    rows: Dict[int, Dict] = {}
    print(f"{'N':>3} {'E*':>5} {'medTTS':>14} {'reach':>8} {'sec':>7}", flush=True)
    t_start = time.time()
    for n in range(args.nmin, args.nmax + 1):
        es = estar(n)
        pmut = (1.0 / n) if cfg_pmut is None else cfg_pmut
        # seed offset 1000*n + s で reference の seed 規約に揃える
        seeds = np.array([1000 * n + s for s in range(args.seeds)],
                         dtype=np.int64)
        t0 = time.time()
        reached, evals, best, totals = mn.run_many(
            n, es, seeds, mn.SEED_RANDOM, 100, 0.9, pmut, 2, 50, 10,
            args.budget)
        dt = time.time() - t0
        tts = [int(x) for x in evals]
        med = median([float(x) for x in tts])
        reached_cnt = int(reached.sum())
        rows[n] = {
            "n": n, "e_star": es, "median_tts": med,
            "reached": reached_cnt, "n_seeds": args.seeds,
            "all_tts": tts, "sec": round(dt, 2),
        }
        print(f"{n:>3} {es:>5} {med:>14.0f} {reached_cnt:>3}/{args.seeds} {dt:>7.1f}",
              flush=True)

    ns = sorted(rows)
    meds = [rows[n]["median_tts"] for n in ns]
    a, b, kappa, r2 = loglinear_fit(ns, meds)
    total = time.time() - t_start
    print(f"\nlog-linear fit N={ns[0]}..{ns[-1]}: "
          f"kappa={kappa:.4f} a={a:.3f} R^2={r2:.4f} ({total:.0f}s)", flush=True)
    print(f"reference (pure-python same config): kappa=1.4193 R^2=0.8684", flush=True)
    out = {"mode": "single", "config": vars(args), "rows": rows,
           "fit": {"a": a, "b": b, "kappa": kappa, "r2": r2},
           "wall_sec": total}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.out}", flush=True)
    return out


def bench_twostage(args):
    ns = [int(x) for x in args.ns.split(",")]
    rows: Dict[int, Dict] = {}
    print(f"{'N':>3} {'E*':>5} {'Q50(med-of-med)':>16} {'reach%':>7} {'sec':>8}",
          flush=True)
    t_start = time.time()
    for n in ns:
        es = estar(n)
        pmut = 1.0 / n
        rep_meds = []
        rep_reach = []
        t0 = time.time()
        total_runs = args.replicate * args.seed
        # 全 run の seed を一意に(n, replicate, seed をエンコード)
        all_seeds = np.array(
            [n * 10_000_000 + r * 100_000 + s
             for r in range(args.replicate) for s in range(args.seed)],
            dtype=np.int64)
        reached, evals, best, totals = mn.run_many(
            n, es, all_seeds, mn.SEED_RANDOM, 100, 0.9, pmut, 2, 50, 10,
            args.budget)
        # replicate ごとに seed 個を切り出して median
        ev = evals.reshape(args.replicate, args.seed)
        rc = reached.reshape(args.replicate, args.seed)
        for r in range(args.replicate):
            rep_meds.append(median([float(x) for x in ev[r]]))
            rep_reach.append(float(rc[r].mean()))
        q = quantile(rep_meds, args.q)
        dt = time.time() - t0
        reach_pct = 100.0 * float(reached.mean())
        rows[n] = {
            "n": n, "e_star": es,
            "q_med_of_med": q, "q": args.q,
            "replicate": args.replicate, "seed": args.seed,
            "total_runs": total_runs,
            "reach_pct": reach_pct,
            "rep_medians": rep_meds,
            "rep_reach": rep_reach,
            "sec": round(dt, 2),
        }
        print(f"{n:>3} {es:>5} {q:>16.0f} {reach_pct:>6.1f}% {dt:>8.1f}",
              flush=True)

    nsk = sorted(rows)
    ys = [rows[n]["q_med_of_med"] for n in nsk]
    a, b, kappa, r2 = loglinear_fit(nsk, ys)
    total = time.time() - t_start
    print(f"\nlog-linear fit (Q{args.q:.2f} of medians) N={nsk}: "
          f"kappa={kappa:.4f} a={a:.3f} R^2={r2:.4f} ({total:.0f}s)", flush=True)
    out = {"mode": "twostage", "config": vars(args), "rows": rows,
           "fit": {"a": a, "b": b, "kappa": kappa, "r2": r2},
           "wall_sec": total}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "twostage"], default="single")
    ap.add_argument("--nmin", type=int, default=27)
    ap.add_argument("--nmax", type=int, default=37)
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--ns", type=str, default="27,30,33,37")
    ap.add_argument("--replicate", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--q", type=float, default=0.50)
    ap.add_argument("--budget", type=int, default=30_000_000)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t_w = time.time()
    warmup()
    print(f"[warmup/JIT compile {time.time() - t_w:.1f}s]", flush=True)

    if args.mode == "single":
        bench_single(args)
    else:
        bench_twostage(args)


if __name__ == "__main__":
    main()
