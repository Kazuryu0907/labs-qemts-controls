"""実験 B: DCQO シードアンサンブルの多様性メトリクス(ローカル CPU 解析)。

外部指摘②「シードアンサンブルの多様性メトリクスを定量化せよ」への回答。

DCQO 量子シード(results/labs/dcqo_seeds_n{N}.json の seeds[i].seed_spins, 50 本/N)を
2 つの比較アンサンブルと分布として区別できるか調べる:
  (i)  一様ランダム ±1 シード 50 本
  (ii) エネルギー一致 SA シード 50 本
       — bench_dcqo_inject.py の EM 生成(_seed_sa_to_target / gen_em_seeds_per_replicate)
         と byte-identical。gen_seed = n*5_000_000 + 800_000 + r, max_flips = n*1_000_000,
         target = DCQO の seed_energy[r]。

各アンサンブルについて:
  - 全ペア Hamming 距離の mean / std / min(生の距離)
  - global bit-flip / reversal 対称性を同一視した距離 d_sym = min over 4 像
    (LABS energy は s -> -s, s -> reverse(s) で不変。同一物理状態の重複を除いた距離)
  - bit ごとの偏り = 平均磁化 m_b = mean_i s_i[b] の分布(mean/std/max|m|)

判定: pairwise-Hamming 分布を KS 検定 + permutation 検定で比較し、DCQO が
SA 一致アンサンブルと区別できるか(区別可能 = 量子シードに構造的差異あり)。

実行: uv run --with numpy,numba,scipy python analyze_seed_diversity.py
"""

from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

# EM 生成は bench_dcqo_inject の njit を再利用(byte-identical 保証)
from bench_dcqo_inject import gen_em_seeds_per_replicate, EM_FALLBACK
from labs_core import energy as py_energy

HERE = os.path.dirname(os.path.abspath(__file__))
SEED_DIR = os.path.join(HERE, "..", "results", "labs")


def load_dcqo(n):
    path = os.path.join(SEED_DIR, f"dcqo_seeds_n{n}.json")
    d = json.load(open(path))
    seeds = sorted(d["seeds"], key=lambda r: r["replicate"])
    spins = np.array([s["seed_spins"] for s in seeds], dtype=np.int8)
    energy = np.array([s["seed_energy"] for s in seeds], dtype=np.int64)
    return spins, energy


def gen_uniform(n, R, rng_seed):
    rng = np.random.default_rng(rng_seed)
    return (rng.integers(0, 2, size=(R, n)).astype(np.int8) * 2 - 1)


def gen_em(n, e_targets, R):
    """bench_dcqo_inject と同一パラメタで energy-matched SA シードを生成。"""
    gen_seeds = np.array(
        [n * 5_000_000 + 800_000 + r for r in range(R)], dtype=np.int64)
    max_flips = n * 1_000_000
    injected, seed_e, seed_fl, status = gen_em_seeds_per_replicate(
        n, e_targets.copy(), max_flips, gen_seeds)
    fallback = int((status == EM_FALLBACK).sum())
    return injected.astype(np.int8), seed_e, seed_fl, fallback


# --- 距離 -------------------------------------------------------------------

def hamming(a, b):
    return int(np.sum(a != b))


def pairwise_hamming(spins):
    R = spins.shape[0]
    out = []
    for i, j in itertools.combinations(range(R), 2):
        out.append(hamming(spins[i], spins[j]))
    return np.array(out, dtype=np.int64)


def sym_images(s):
    """LABS 対称群 (id, global flip, reversal, flip+reversal) の 4 像。"""
    return [s, -s, s[::-1], -s[::-1]]


def sym_distance(a, b):
    """global bit-flip / reversal を同一視した最小 Hamming 距離。"""
    return min(hamming(a, img) for img in sym_images(b))


def pairwise_sym(spins):
    R = spins.shape[0]
    out = []
    for i, j in itertools.combinations(range(R), 2):
        out.append(sym_distance(spins[i], spins[j]))
    return np.array(out, dtype=np.int64)


def magnetization(spins):
    """bit ごとの平均磁化 m_b = mean_i s_i[b]。"""
    return spins.mean(axis=0)


def perm_test_meandiff(x, y, n_perm=20000, rng_seed=12345):
    """2 標本平均差の permutation 検定(two-sided)。"""
    rng = np.random.default_rng(rng_seed)
    obs = abs(x.mean() - y.mean())
    pool = np.concatenate([x, y])
    nx = len(x)
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        d = abs(pool[:nx].mean() - pool[nx:].mean())
        if d >= obs - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (n_perm + 1)


def summarize(name, spins):
    R, n = spins.shape
    ph = pairwise_hamming(spins)
    ps = pairwise_sym(spins)
    m = magnetization(spins)
    n_unique = len({spins[i].tobytes() for i in range(R)})
    return {
        "name": name,
        "R": R,
        "n": n,
        "n_unique": n_unique,
        "ham_mean": float(ph.mean()),
        "ham_std": float(ph.std()),
        "ham_min": int(ph.min()),
        "ham_max": int(ph.max()),
        "ham_mean_frac": float(ph.mean() / n),
        "sym_mean": float(ps.mean()),
        "sym_std": float(ps.std()),
        "sym_min": int(ps.min()),
        "mag_mean": float(m.mean()),
        "mag_absmax": float(np.abs(m).max()),
        "mag_std": float(m.std()),
        "_ph": ph,
        "_ps": ps,
    }


def fmt_row(s):
    return (f"| {s['name']:<14} | {s['n_unique']:>3}/{s['R']} "
            f"| {s['ham_mean']:6.2f} | {s['ham_std']:5.2f} | {s['ham_min']:>3} "
            f"| {s['ham_mean_frac']:.3f} "
            f"| {s['sym_mean']:6.2f} | {s['sym_min']:>3} "
            f"| {s['mag_absmax']:.3f} | {s['mag_std']:.3f} |")


def main():
    Ns = [27, 28, 29]
    results = {}
    print("# 実験 B: シードアンサンブル多様性メトリクス\n")
    for n in Ns:
        dcqo_spins, dcqo_e = load_dcqo(n)
        R = dcqo_spins.shape[0]

        # energy 検算(JSON の seed_spins から再計算)
        verify_ok = all(
            py_energy([int(x) for x in dcqo_spins[r]]) == int(dcqo_e[r])
            for r in range(R))

        unif = gen_uniform(n, R, rng_seed=n * 777 + 11)
        em, em_e, em_fl, em_fallback = gen_em(n, dcqo_e, R)

        # EM が target energy に一致しているか検算
        em_match = int(np.sum(em_e == dcqo_e))

        s_dcqo = summarize("DCQO", dcqo_spins)
        s_unif = summarize("uniform", unif)
        s_em = summarize("EM-SA", em)

        # KS 検定 + permutation: pairwise-Hamming 分布 DCQO vs EM, DCQO vs uniform
        ks_em = stats.ks_2samp(s_dcqo["_ph"], s_em["_ph"])
        ks_un = stats.ks_2samp(s_dcqo["_ph"], s_unif["_ph"])
        # 対称同一視版でも
        ks_em_sym = stats.ks_2samp(s_dcqo["_ps"], s_em["_ps"])
        ks_un_sym = stats.ks_2samp(s_dcqo["_ps"], s_unif["_ps"])
        # permutation 平均差 (DCQO vs EM, raw hamming)
        pm_obs, pm_p = perm_test_meandiff(s_dcqo["_ph"], s_em["_ph"])

        results[n] = {
            "verify_ok": verify_ok,
            "em_match": f"{em_match}/{R}",
            "em_fallback": em_fallback,
            "rows": [s_dcqo, s_unif, s_em],
            "ks_em": ks_em, "ks_un": ks_un,
            "ks_em_sym": ks_em_sym, "ks_un_sym": ks_un_sym,
            "pm_obs": pm_obs, "pm_p": pm_p,
        }

        print(f"## N={n}  (energy 検算: {'OK' if verify_ok else 'FAIL'}, "
              f"EM energy 一致 {em_match}/{R}, EM fallback {em_fallback})\n")
        print("| ensemble | uniq | ham_mean | std | min | mean/n "
              "| sym_mean | sym_min | |mag|max | mag_std |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for s in (s_dcqo, s_unif, s_em):
            print(fmt_row(s))
        print()
        print(f"- KS(DCQO vs EM-SA, raw Hamming): D={ks_em.statistic:.3f} "
              f"p={ks_em.pvalue:.4f}")
        print(f"- KS(DCQO vs uniform, raw Hamming): D={ks_un.statistic:.3f} "
              f"p={ks_un.pvalue:.4f}")
        print(f"- KS(DCQO vs EM-SA, sym-identified): D={ks_em_sym.statistic:.3f} "
              f"p={ks_em_sym.pvalue:.4f}")
        print(f"- KS(DCQO vs uniform, sym-identified): D={ks_un_sym.statistic:.3f} "
              f"p={ks_un_sym.pvalue:.4f}")
        print(f"- permutation(DCQO vs EM-SA, |mean diff|): "
              f"obs={pm_obs:.3f} p={pm_p:.4f}")
        print()

    # 総合判定
    print("## 総合判定\n")
    distinguishable_em = []
    for n in Ns:
        r = results[n]
        sig = (r["ks_em"].pvalue < 0.05) or (r["pm_p"] < 0.05) \
            or (r["ks_em_sym"].pvalue < 0.05)
        distinguishable_em.append(sig)
        print(f"- N={n}: DCQO vs EM-SA 区別 "
              f"{'可能(有意)' if sig else '不能(分布として区別できず)'} "
              f"[KS p={r['ks_em'].pvalue:.4f}, sym-KS p={r['ks_em_sym'].pvalue:.4f}, "
              f"perm p={r['pm_p']:.4f}]")
    n_sig = sum(distinguishable_em)
    print()
    if n_sig == 0:
        print(f"=> 全 {len(Ns)} N で DCQO と EM-SA は pairwise-Hamming 分布として"
              f"**区別不能**(量子シードに energy 以外の構造的多様性差なし)。")
    else:
        print(f"=> {n_sig}/{len(Ns)} N で有意差あり(要検討)。")


if __name__ == "__main__":
    main()
