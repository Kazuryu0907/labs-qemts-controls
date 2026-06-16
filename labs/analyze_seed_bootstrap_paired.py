"""M2 Δκ の paired ブートストラップ(共通乱数設計を活用)。

bench_seed_ablation.py の run_seeds = n*1e7 + r*1e5 + s は条件 C0/C1/C2 で同一
→ 同じ (n,r,s) の run は MTS 内部 RNG を共有(共通乱数)。replicate r は条件間で
対応が付くので、Δκ は replicate idx を条件間で共有して復元抽出する paired
ブートストラップが正当。独立差版(analyze_seed_bootstrap.py)より CI が締まる
はず(相関が正なら)。相関 ≈0 なら独立版と一致する(それ自体も報告)。

usage: python analyze_seed_bootstrap_paired.py [B] [dir]
"""

import json
import os
import sys

import numpy as np


def loglinear_kappa(ns, q):
    x = np.asarray(ns, float)
    y = np.log(np.asarray(q, float))
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(np.exp(b)), float(r2)


def load(cond, unit, d):
    data = json.load(open(os.path.join(d, f"seedabl_{cond}.json")))
    rows = data["rows"]
    ns = sorted(int(k) for k in rows)
    key = f"rep_medians_{unit}"
    reps = []
    for n in ns:
        a = np.asarray(rows[str(n)][key], float)
        reps.append(np.maximum(a, 1.0))  # TTS=0 floor=1 (log 用)
    return ns, reps


def paired_boot(ns, reps0, reps1, B, rng):
    """replicate idx を両条件で共有して Δκ_b を B 本返す。"""
    dks = np.empty(B)
    for b in range(B):
        q0 = np.empty(len(ns))
        q1 = np.empty(len(ns))
        for i in range(len(ns)):
            R = len(reps0[i])
            idx = rng.integers(0, R, R)  # 同じ idx を両条件に適用
            q0[i] = np.median(reps0[i][idx])
            q1[i] = np.median(reps1[i][idx])
        k0, _ = loglinear_kappa(ns, q0)
        k1, _ = loglinear_kappa(ns, q1)
        dks[b] = k1 - k0
    return dks


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    d = sys.argv[2] if len(sys.argv) > 2 else "."
    rng = np.random.default_rng(20260611)
    for unit in ("eval", "step"):
        print(f"\n========== unit = {unit}-TTS  (paired, B={B}) ==========")
        ns, reps0 = load("C0", unit, d)
        k0, _ = loglinear_kappa(ns, [np.median(r) for r in reps0])
        for cond in ("C1", "C2"):
            ns1, reps1 = load(cond, unit, d)
            assert ns1 == ns
            # per-N 相関(共通乱数がどれだけ効いているか)
            cors = [np.corrcoef(reps0[i], reps1[i])[0, 1] for i in range(len(ns))]
            k1, _ = loglinear_kappa(ns, [np.median(r) for r in reps1])
            dks = paired_boot(ns, reps0, reps1, B, rng)
            lo, hi = np.percentile(dks, [2.5, 97.5])
            p_ge0 = float(np.mean(dks >= 0))
            sig = "SIG" if hi < 0 or lo > 0 else "n.s."
            print(f"  Δκ({cond}-C0) point={k1 - k0:+.4f}  "
                  f"95%CI=[{lo:+.4f}, {hi:+.4f}]  P(Δκ>=0)={p_ge0:.4f} -> {sig}")
            print(f"    corr(C0,{cond}) per-N: median={np.median(cors):+.3f} "
                  f"range=[{min(cors):+.3f}, {max(cors):+.3f}]")


if __name__ == "__main__":
    main()
