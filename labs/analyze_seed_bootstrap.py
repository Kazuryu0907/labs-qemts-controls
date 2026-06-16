"""M2 シードアブレーションの κ に二段(replicate)ブートストラップ CI を付ける。

保存済み seedabl_{C0,C1,C2}.json の rep_medians(各 N に replicate=50 個の
per-replicate median)だけを使い、再実行せずに κ の 95%CI と Δκ の有意性を出す。

二段ブートストラップ(plan §4 準拠、ただし seed 層は rep_medians 形成時に既収束):
  for b in 1..B:
    各 N で 50 個の rep_median を復元抽出 → median = Q0.50(N)
    log Q0.50(N) = a + bN を最小二乗 fit → κ_b = exp(b)
  κ の点推定 = 全データの fit、CI = κ_b の [2.5, 97.5] percentile。
Δκ(Ci−C0)は独立ブートストラップ標本差 κ_Ci_b − κ_C0_b の分布から CI と
P(Δκ>=0)(片側 p 値的指標)を出す。eval-TTS / step-TTS 両単位。
"""

import json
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


def load(cond, unit):
    d = json.load(open(f"seedabl_{cond}.json"))
    rows = d["rows"]
    ns = sorted(int(k) for k in rows)
    key = f"rep_medians_{unit}"
    # TTS=0(シードが既に最適)は log のため floor=1。ゼロ件数も数える。
    reps, zeros = [], []
    for n in ns:
        a = np.asarray(rows[str(n)][key], float)
        zeros.append(int(np.sum(a <= 0)))
        reps.append(np.maximum(a, 1.0))
    return ns, reps, zeros


def boot_kappa(ns, reps, B, rng):
    """各 N の rep_medians を復元抽出 → Q0.50 → κ。B 本返す。"""
    R = len(reps[0])
    ks = np.empty(B)
    for b in range(B):
        q = np.empty(len(ns))
        for i, rep in enumerate(reps):
            idx = rng.integers(0, len(rep), len(rep))
            q[i] = np.median(rep[idx])
        ks[b], _ = loglinear_kappa(ns, q)
    return ks


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    rng = np.random.default_rng(20260611)
    for unit in ("eval", "step"):
        print(f"\n========== unit = {unit}-TTS  (B={B}) ==========")
        K = {}
        point = {}
        for cond in ("C0", "C1", "C2"):
            ns, reps, zeros = load(cond, unit)
            q0 = [float(np.median(r)) for r in reps]
            kp, r2 = loglinear_kappa(ns, q0)
            ks = boot_kappa(ns, reps, B, rng)
            lo, hi = np.percentile(ks, [2.5, 97.5])
            K[cond] = ks
            point[cond] = kp
            zinfo = f"  zeros/N={dict((n,z) for n,z in zip(ns,zeros) if z)}" if any(zeros) else ""
            print(f"  {cond}: kappa={kp:.4f}  R2={r2:.3f}  "
                  f"95%CI=[{lo:.4f}, {hi:.4f}]  (boot mean {ks.mean():.4f}){zinfo}")
        # Δκ vs C0(独立標本差)
        for cond in ("C1", "C2"):
            d = K[cond] - K["C0"]
            lo, hi = np.percentile(d, [2.5, 97.5])
            p_ge0 = float(np.mean(d >= 0))  # Δκ>=0 の確率(圧縮なしの片側指標)
            dpoint = point[cond] - point["C0"]
            sig = "SIG(圧縮有意)" if hi < 0 else ("SIG(増加)" if lo > 0 else "n.s.(CI が 0 跨ぎ)")
            print(f"  Δκ({cond}-C0): {dpoint:+.4f}  95%CI=[{lo:+.4f}, {hi:+.4f}]  "
                  f"P(Δκ>=0)={p_ge0:.4f}  -> {sig}")


if __name__ == "__main__":
    main()
