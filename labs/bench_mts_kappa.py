"""MTS スケーリング指数 κ の測定ドライバ。

各 N で n_seeds 回の独立 run の median TTS を取り、log-linear fit:
  log median_TTS(N) = a + b N,   κ = exp(b)
で κ を推定。M1 ゲート(random seed で κ ∈ [1.34,1.39] 再現)用。

粗測定:  python bench_mts_kappa.py --nmin 20 --nmax 30 --seeds 25
本測定はこれを replicate × seed の二段に拡張(plan §4)。ここでは per-N の
seed median を点として単純 fit する coarse 版。

注意(plan §6, feedback_cpu_profile_isolation): 他の重い job と並列実行しない。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from typing import Dict, List

from labs_optima import estar
from mts import MTSConfig, run_mts, seed_random


def median(xs: List[float]) -> float:
    ys = sorted(xs)
    m = len(ys)
    if m == 0:
        return float("nan")
    return ys[m // 2] if m % 2 else 0.5 * (ys[m // 2 - 1] + ys[m // 2])


def loglinear_fit(ns: List[int], medians: List[float]):
    """log y = a + b N の最小二乗。κ=exp(b), R^2 を返す。"""
    xs = [float(n) for n in ns]
    ys = [math.log(v) for v in medians]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmin", type=int, default=20)
    ap.add_argument("--nmax", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--budget", type=int, default=200_000_000)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    cfg = MTSConfig(max_evals=args.budget)
    rows: Dict[int, Dict] = {}
    t_start = time.time()
    print(f"{'N':>3} {'E*':>5} {'medTTS':>12} {'reach':>6} {'sec':>7}", flush=True)
    for n in range(args.nmin, args.nmax + 1):
        es = estar(n)
        tts: List[int] = []
        reached_cnt = 0
        t0 = time.time()
        for s in range(args.seeds):
            rng = random.Random(1000 * n + s)
            res = run_mts(n, es, seed_random, rng, cfg)
            tts.append(res.evals_to_opt)
            reached_cnt += int(res.reached)
        med = median([float(x) for x in tts])
        dt = time.time() - t0
        rows[n] = {
            "n": n, "e_star": es, "median_tts": med,
            "reached": reached_cnt, "n_seeds": args.seeds,
            "all_tts": tts, "sec": round(dt, 2),
        }
        print(f"{n:>3} {es:>5} {med:>12.0f} {reached_cnt:>3}/{args.seeds} {dt:>7.1f}",
              flush=True)

    ns = sorted(rows)
    meds = [rows[n]["median_tts"] for n in ns]
    a, b, kappa, r2 = loglinear_fit(ns, meds)
    total = time.time() - t_start
    print(f"\nlog-linear fit over N={ns[0]}..{ns[-1]}: "
          f"kappa={kappa:.4f}  a={a:.3f}  R^2={r2:.4f}  ({total:.0f}s total)")
    print(f"target M1: kappa in [1.34, 1.39]  -> "
          f"{'OK' if 1.34 <= kappa <= 1.39 else 'OUT OF RANGE'}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({
                "config": vars(args),
                "rows": rows,
                "fit": {"a": a, "b": b, "kappa": kappa, "r2": r2},
            }, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
