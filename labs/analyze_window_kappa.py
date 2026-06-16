"""スライディング窓 [N0, N0+W-1] での κ と Δκ(seeded−unseeded) の窓依存解析。

目的(指し手2): N が大きくなるにつれ Δκ が縮む(0 に向かう)なら「シーディングは
prefactor を動かすだけで漸近指数は不変」の直接証拠。逆に Δκ が N に依らず
一定なら真の指数圧縮。wide データ(seedabl_wide_C0/C1, N=27..44)に適用する。

usage: python analyze_window_kappa.py C0.json C1.json [W] [B]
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


def load(path, unit):
    data = json.load(open(path))
    rows = data["rows"]
    ns = sorted(int(k) for k in rows)
    reps, reach = [], []
    for n in ns:
        a = np.asarray(rows[str(n)][f"rep_medians_{unit}"], float)
        reps.append(np.maximum(a, 1.0))
        reach.append(float(rows[str(n)].get("reach_pct", 100.0)))
    return ns, reps, reach


def boot_dk(ns_w, reps0_w, reps1_w, B, rng):
    dks = np.empty(B)
    for b in range(B):
        q0 = np.empty(len(ns_w))
        q1 = np.empty(len(ns_w))
        for i in range(len(ns_w)):
            idx0 = rng.integers(0, len(reps0_w[i]), len(reps0_w[i]))
            idx1 = rng.integers(0, len(reps1_w[i]), len(reps1_w[i]))
            q0[i] = np.median(reps0_w[i][idx0])
            q1[i] = np.median(reps1_w[i][idx1])
        k0, _ = loglinear_kappa(ns_w, q0)
        k1, _ = loglinear_kappa(ns_w, q1)
        dks[b] = k1 - k0
    return dks


def main():
    p0, p1 = sys.argv[1], sys.argv[2]
    W = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
    rng = np.random.default_rng(20260611)
    for unit in ("eval", "step"):
        ns, reps0, reach0 = load(p0, unit)
        ns1, reps1, reach1 = load(p1, unit)
        common = sorted(set(ns) & set(ns1))
        i0 = {n: ns.index(n) for n in common}
        i1 = {n: ns1.index(n) for n in common}
        print(f"\n===== unit={unit}-TTS  W={W}  B={B}  N common={common} =====")
        print(f"{'window':>10} {'k_C0':>7} {'k_C1':>7} {'dk':>8} "
              f"{'95%CI':>20} {'P>=0':>7} {'minreach%':>9}")
        for s in range(len(common) - W + 1):
            ns_w = common[s:s + W]
            r0 = [reps0[i0[n]] for n in ns_w]
            r1 = [reps1[i1[n]] for n in ns_w]
            k0, _ = loglinear_kappa(ns_w, [np.median(r) for r in r0])
            k1, _ = loglinear_kappa(ns_w, [np.median(r) for r in r1])
            dks = boot_dk(ns_w, r0, r1, B, rng)
            lo, hi = np.percentile(dks, [2.5, 97.5])
            p = float(np.mean(dks >= 0))
            mr = min(min(reach0[i0[n]] for n in ns_w),
                     min(reach1[i1[n]] for n in ns_w))
            print(f"[{ns_w[0]},{ns_w[-1]}]".rjust(10) +
                  f" {k0:7.4f} {k1:7.4f} {k1 - k0:+8.4f} "
                  f"[{lo:+.4f},{hi:+.4f}]".rjust(20) +
                  f" {p:7.4f} {mr:9.2f}")


if __name__ == "__main__":
    main()
