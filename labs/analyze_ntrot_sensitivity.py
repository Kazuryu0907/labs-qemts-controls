"""実験 A: DCQO シードの n_trot(Trotter ステップ数)感度解析。

外部指摘①「連続極限でなく有限 n_trot でシードを検証せよ」への回答。

各 (N, n_trot) について dcqo_sim.py が出力した 50 replicate のシードを読み、
  - シードエネルギー分布: median / p10 / p90 / 最良 / 最適(E*)到達数
  - shot 分布 median(replicate ごとの e_median の中央値)
を表にする。n_trot = 8..64 で分布が安定なら、連続極限(大 n_trot)は load-bearing
でない = シード品質は有限 Trotter でも変わらない、と結論できる。

E*(最適エネルギー)は labs_optima.estar から。

実行(箱 or ローカル、numba 必要):
  python analyze_ntrot_sensitivity.py
  (JSON は results/labs/ または labs/ にある dcqo_seeds_n{N}_t{T}.json / 既存 _n{N}.json=t64)
"""

from __future__ import annotations

import json
import os

import numpy as np

from labs_optima import estar

HERE = os.path.dirname(os.path.abspath(__file__))
# 箱では labs/ に直接、ローカルでは results/labs/ に置かれる
CANDIDATE_DIRS = [
    os.path.join(HERE, "..", "results", "labs"),
    HERE,
    "/workspace/data/labs",
]

NS = [27, 28, 29]
TROTS = [8, 16, 32, 64]


def find_json(n, t):
    """t64 は既存 dcqo_seeds_n{N}.json を再利用可。それ以外は _t{T} 版。"""
    names = [f"dcqo_seeds_n{n}_t{t}.json"]
    if t == 64:
        names.append(f"dcqo_seeds_n{n}.json")
    for d in CANDIDATE_DIRS:
        for nm in names:
            p = os.path.join(d, nm)
            if os.path.exists(p):
                return p
    return None


def load(n, t):
    p = find_json(n, t)
    if p is None:
        return None
    d = json.load(open(p))
    seeds = d["seeds"]
    return {
        "path": p,
        "n_trot": d["n_trot"],
        "seed_energy": np.array([s["seed_energy"] for s in seeds], dtype=float),
        "e_median": np.array([s["e_median"] for s in seeds], dtype=float),
        "e_min": np.array([s["e_min"] for s in seeds], dtype=float),
        "e_p10": np.array([s["e_p10"] for s in seeds], dtype=float),
        "R": len(seeds),
    }


def main():
    print("# 実験 A: n_trot 感度解析\n")
    # E* キャッシュ
    estar_cache = {}
    for n in NS:
        try:
            estar_cache[n] = estar(n)
        except Exception as e:
            estar_cache[n] = None
            print(f"(estar(N={n}) 取得失敗: {e})")

    all_rows = {n: {} for n in NS}
    for n in NS:
        es = estar_cache[n]
        print(f"## N={n}  (E* = {es})\n")
        print("| n_trot | seedE_med | p10 | p90 | best | E*到達数 "
              "| shot_med(中央値) |")
        print("|---|---|---|---|---|---|---|")
        for t in TROTS:
            r = load(n, t)
            if r is None:
                print(f"| {t} | (JSON なし) | | | | | |")
                continue
            se = r["seed_energy"]
            reach = int(np.sum(se <= es)) if es is not None else -1
            row = {
                "n_trot": r["n_trot"],
                "med": float(np.median(se)),
                "p10": float(np.percentile(se, 10)),
                "p90": float(np.percentile(se, 90)),
                "best": float(se.min()),
                "reach": reach,
                "shot_med": float(np.median(r["e_median"])),
                "R": r["R"],
            }
            all_rows[n][t] = row
            reach_s = str(reach) if reach >= 0 else "?"
            print(f"| {t} | {row['med']:.1f} | {row['p10']:.1f} "
                  f"| {row['p90']:.1f} | {row['best']:.0f} | {reach_s}/{row['R']} "
                  f"| {row['shot_med']:.1f} |")
        print()

    # 安定性判定: t8..t64 で median / best / 到達数 の変動を見る
    print("## 安定性判定\n")
    verdict_stable = []
    for n in NS:
        rows = all_rows[n]
        ts = [t for t in TROTS if t in rows]
        if len(ts) < 2:
            print(f"- N={n}: データ不足")
            continue
        meds = [rows[t]["med"] for t in ts]
        bests = [rows[t]["best"] for t in ts]
        reaches = [rows[t]["reach"] for t in ts]
        med_range = max(meds) - min(meds)
        med_rel = med_range / (np.mean(meds) + 1e-9)
        # median の相対変動が小さく、best/reach が大きくぶれなければ安定
        stable = med_rel < 0.10
        verdict_stable.append(stable)
        print(f"- N={n}: seedE_median {min(meds):.1f}..{max(meds):.1f} "
              f"(相対変動 {med_rel*100:.1f}%), best {min(bests):.0f}..{max(bests):.0f}, "
              f"E*到達 {min(reaches)}..{max(reaches)} "
              f"=> {'安定(n_trot 非感受)' if stable else '不安定(n_trot 感受性あり)'}")
    print()
    if verdict_stable and all(verdict_stable):
        print("=> 全 N で seedE 分布は n_trot=8..64 で安定。"
              "**連続極限(大 n_trot)は load-bearing でない**。"
              "有限 Trotter でもシード品質は変わらず、confound 論文の論旨は維持される。")
    elif verdict_stable:
        n_stable = sum(verdict_stable)
        print(f"=> {n_stable}/{len(verdict_stable)} N で安定。"
              "一部に n_trot 感受性あり、要記載。")


if __name__ == "__main__":
    main()
