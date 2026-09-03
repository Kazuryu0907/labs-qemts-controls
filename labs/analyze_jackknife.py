#!/usr/bin/env python3
"""論文が報告する CI / P 値 (N 方向の delete-one jackknife) を再計算する。

複数の N をまとめて得る量 (kappa の fit、範囲ごとの幾何平均、統合比) は、
独立反復だけを再標本する二段階 bootstrap では N ごとの TTS が対数線形から
外れる分 (本設定で残差 0.23 dex) が分散に入らない。そこで N を 1 つずつ
落とす jackknife で区間と P 値を与える。単一 N の量 (chi ladder、交差窓の
per-N 比) は N 方向の変動を持たないので二段階 bootstrap のままで、本script
の対象外。

  python3 labs/analyze_jackknife.py
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "results", "labs")


def rows(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)["rows"]


def kappa(vals, ns):
    """log Q50(N) = a + b N の最小二乗 fit から kappa = exp(b)。"""
    return float(np.exp(np.polyfit(np.asarray(ns, float), np.log(vals), 1)[0]))


def jackknife(stat, ns, n_params=1):
    """stat(ns) を N の delete-one jackknife で評価し (点推定, SE, CI, P) を返す。

    自由度は n - n_params。kappa の対数線形 fit は切片と傾きで 2 個、
    幾何平均は 1 個を消費する。
    """
    full = stat(ns)
    reps = np.array([stat([n for j, n in enumerate(ns) if j != i])
                     for i in range(len(ns))])
    n = len(ns)
    se = math.sqrt((n - 1) / n * ((reps - reps.mean()) ** 2).sum())
    df = max(n - n_params, 1)
    tc = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(abs(full / se), df) if se > 0 else 0.0
    return full, se, full - tc * se, full + tc * se, p


def dkappa(a, b, key="q_eval"):
    """条件 a と b の kappa の差を N の関数として返す stat を作る。"""
    return lambda ns: (kappa([a[str(n)][key] for n in ns], ns)
                       - kappa([b[str(n)][key] for n in ns], ns))


def geo_ratio(a, b, key="q_eval"):
    """各 N の比の幾何平均。"""
    return lambda ns: math.exp(np.mean([math.log(a[str(n)][key] / b[str(n)][key])
                                        for n in ns]))


def line(label, r, unit=""):
    full, se, lo, hi, p = r
    sig = "SIG " if (hi < 0 or lo > 0) else "n.s."
    print(f"  {label:34s} {full:+.4f}{unit}  SE={se:.4f}  "
          f"95%CI=[{lo:+.4f},{hi:+.4f}]  P={p:.2e}  {sig}")


def main():
    C0, C1, C1M1, C3 = (rows("seedabl_C0.json"), rows("seedabl_C1.json"),
                        rows("seedabl_C1_M1.json"), rows("seedabl_C3.json"))
    W0, W3 = rows("seedabl_wide_C0.json"), rows("seedabl_wide_C3.json")
    W1 = rows("seedabl_wide_C1_merged.json")
    tgt = list(range(27, 38))

    print("\n[1] 対象窓 [27,37] の Delta-kappa")
    line("C1 - C0", jackknife(dkappa(C1, C0), tgt, 2))
    line("C3 - C0", jackknife(dkappa(C3, C0), tgt, 2))
    line("C3 - C1(best-of-1)", jackknife(dkappa(C3, C1M1), tgt, 2))

    print("\n[2] 幅 10 の窓を動かしたときの Delta-kappa (wide キャンペーン)")
    for n0 in range(27, 36):
        ns = list(range(n0, n0 + 10))
        line(f"C1 - C0  [{n0},{n0+9}]", jackknife(dkappa(W1, W0), ns, 2))
    print()
    for n0 in (28, 29, 32):
        ns = list(range(n0, n0 + 10))
        line(f"C3 - C0  [{n0},{n0+9}]", jackknife(dkappa(W3, W0), ns, 2))

    print("\n[3] 範囲ごとの中央値 TTS 比 (幾何平均)")
    for a, b, lab in ((W1, W3, "C1/C3"), (W1, W0, "C1/C0"), (W3, W0, "C3/C0")):
        for lo, hi in ((27, 32), (33, 40), (41, 44)):
            ns = list(range(lo, hi + 1))
            full, se, l, h, _ = jackknife(geo_ratio(a, b), ns, 1)
            sig = "SIG " if (h < 1 or l > 1) else "n.s."
            print(f"  {lab} [{lo},{hi}]{'':18s} {full:.3f}   "
                  f"95%CI=[{l:.3f},{h:.3f}]  {sig}")

    print("\n[4] 交差窓 N=41,43,45,47 の統合比 QD/EM")
    QD = rows("inject_mps_QD_n41-47.json")
    EM = rows("inject_mps_EM_n41-47.json")
    ns = [41, 43, 45, 47]
    full, se, lo, hi, _ = jackknife(geo_ratio(QD, EM), ns, 1)
    print(f"  QD/EM (pooled){'':20s} {full:.3f}   95%CI=[{lo:.3f},{hi:.3f}]")
    print(f"  量子固有の傾き差なら N=47 で (1.24/1.37)^6 = "
          f"{(1.24/1.37)**6:.3f} まで下がるはず\n")


if __name__ == "__main__":
    main()
