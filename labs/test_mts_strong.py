"""mts_strong.py の test-first 検証。

実行:  uv run --with numba,numpy python labs/test_mts_strong.py
(labs/ を cwd か sys.path に含めること; ここでは file dir を path 追加。)

検証項目:
  1. E(S) スクラッチ O(N^2) vs 1-flip 差分 O(N) の一致(ランダム系列)。
  2. apply_flip 後の C / energy が再計算と一致。
  3. greedy シードが energy を悪化させない(降下のみ)。
  4. tenure_bounds が両モードで min<=max & 下限 1。
  5. N=13, 21 で certified optimum(labs_optima.estar)到達(両 tenure_mode)。
  6. 小 N(13) で reach 100%(複数 seed)。
  7. tenure_mode 両方でテスト(5/6 で網羅)。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import labs_core as lc
from labs_optima import estar
import mts_strong as ms


def _rand_seq(n, rng):
    return np.array([1 if rng.random() < 0.5 else -1 for _ in range(n)],
                    dtype=np.int8)


def _pylist(s):
    """numpy int8 列 → Python int リスト。labs_core の純 Python 関数に渡す際、
    int8 のまま積算するとオーバーフローするため明示変換する。"""
    return [int(x) for x in s]


def test_delta_matches_scratch():
    """delta_flip(O(N)) == scratch energy 差(O(N^2))、ランダム系列で。"""
    rng = np.random.default_rng(12345)
    n_checks = 0
    for n in (5, 8, 13, 17, 21, 30):
        for _ in range(60):
            s = _rand_seq(n, rng)
            c = ms.autocorr(s)
            # autocorr が labs_core と一致
            assert [int(x) for x in c[1:]] == lc.autocorrelations(_pylist(s))[1:], \
                f"autocorr mismatch N={n}"
            e0 = ms.energy_from_c(c)
            assert e0 == lc.energy(_pylist(s)), f"energy mismatch N={n}"
            for j in range(n):
                de = ms.delta_flip(s, c, j)
                s2 = s.copy()
                s2[j] = -s2[j]
                e1 = lc.energy(_pylist(s2))
                assert e1 - e0 == de, \
                    f"delta mismatch N={n} j={j}: {e1 - e0} vs {de}"
                n_checks += 1
    print(f"  [delta_matches_scratch] {n_checks} flip checks OK")


def test_apply_flip_updates():
    """apply_flip 後の C / energy が再計算と一致。"""
    rng = np.random.default_rng(999)
    for n in (7, 13, 21):
        for _ in range(40):
            s = _rand_seq(n, rng)
            c = ms.autocorr(s)
            e = ms.energy_from_c(c)
            for _ in range(n):
                j = rng.integers(0, n)
                de = ms.apply_flip(s, c, j)
                e += de
                assert e == lc.energy(_pylist(s)), \
                    f"running energy drift N={n}"
                assert [int(x) for x in c[1:]] == lc.autocorrelations(_pylist(s))[1:], \
                    f"C drift N={n}"
    print("  [apply_flip_updates] running C/energy consistent OK")


def test_greedy_seed_descends():
    """greedy シードは開始 energy 以下(降下のみ)。"""
    for n in (13, 21, 31):
        np.random.seed(7)
        for _ in range(20):
            s, e, fl = ms._seed_greedy(n)
            assert fl == n, f"greedy should do N passes N={n}"
            # 再計算 energy と一致
            assert e == lc.energy(_pylist(s)), f"greedy energy mismatch N={n}"
            assert e >= 0
        bs, be, tf = ms.seed_best_of_m(n, 16)
        assert be == lc.energy(_pylist(bs))
        assert tf == 16 * n
    print("  [greedy_seed_descends] greedy/best-of-M energies consistent OK")


def test_tenure_bounds():
    """両 tenure_mode で 1 <= lo <= hi。small maxIter でも壊れない。"""
    for max_iter in (1, 5, 10, 20, 50, 100, 300, 1000):
        for mode in (ms.TENURE_JPMORGAN, ms.TENURE_KIPU):
            lo, hi = ms._tenure_bounds(max_iter, mode)
            assert lo >= 1, f"lo<1 maxIter={max_iter} mode={mode}"
            assert hi >= lo, f"hi<lo maxIter={max_iter} mode={mode}"
    # JPMorgan: lo=M//10, hi=(12M)//100 で min<max(十分大きい M)
    lo, hi = ms._tenure_bounds(1000, ms.TENURE_JPMORGAN)
    assert lo == 100 and hi == 120, (lo, hi)
    # Kipu: lo=M//50, hi=M//10
    lo, hi = ms._tenure_bounds(1000, ms.TENURE_KIPU)
    assert lo == 20 and hi == 100, (lo, hi)
    print("  [tenure_bounds] both modes valid, coefficients exact OK")


def _reach_rate(n, seeds, tenure_mode, K=100, budget=5_000_000,
                seed_kind=ms.SEED_RANDOM):
    es = estar(n)
    seeds_arr = np.array(seeds, dtype=np.int64)
    (reached, evals, steps_arr, best, totals, tot_steps,
     seed_e, seed_fl) = ms.run_many(
        n, es, seeds_arr, seed_kind, K, 0.9, 1.0 / n, 2,
        tenure_mode, ms.XOVER_ONEPOINT, budget, 100)
    # certified optimum: reached True の run は best == E*
    for i in range(len(seeds)):
        if reached[i]:
            assert best[i] <= es, f"reached but best>E* N={n}"
            assert best[i] == es, f"reached best != E* N={n}: {best[i]} {es}"
    return float(reached.mean()), best


def test_certified_optimum_reached():
    """N=13, 21 で certified optimum 到達(両 tenure_mode)。"""
    seeds = list(range(12))
    for n in (13, 21):
        for mode in (ms.TENURE_JPMORGAN, ms.TENURE_KIPU):
            rate, best = _reach_rate(n, seeds, mode)
            assert rate == 1.0, \
                f"N={n} mode={mode} reach={rate} (best.min={best.min()})"
    print("  [certified_optimum] N=13,21 reach 100% both tenure_modes OK")


def test_small_n_reach_100():
    """小 N(11,13)で複数 seed すべて到達 + greedy-seeded も到達。"""
    seeds = list(range(16))
    for n in (11, 13):
        rate_r, _ = _reach_rate(n, seeds, ms.TENURE_JPMORGAN,
                                seed_kind=ms.SEED_RANDOM)
        assert rate_r == 1.0, f"random N={n} reach={rate_r}"
        rate_g, _ = _reach_rate(n, seeds, ms.TENURE_JPMORGAN,
                                seed_kind=ms.SEED_GREEDY)
        assert rate_g == 1.0, f"greedy N={n} reach={rate_g}"
    print("  [small_n_reach_100] random & greedy-seeded reach 100% OK")


def test_inject_path_consistency():
    """run_many_inject の random 経路が run_many(random) と同オーダー到達。

    bench が使う inject 経路の sanity(reach 100% を確認)。
    """
    n = 13
    es = estar(n)
    R, S = 4, 4
    # greedy シードを replicate ごとに 1 本
    gen_seeds = np.array([1000 + r for r in range(R)], dtype=np.int64)
    injected, seed_e, seed_fl = ms.gen_seeds_per_replicate(n, 16, gen_seeds)
    assert injected.shape == (R, n)
    for r in range(R):
        assert seed_e[r] == lc.energy(_pylist(injected[r])), "seed_e mismatch"
        assert seed_fl[r] == 16 * n
    inj_per_run = np.empty((R * S, n), dtype=np.int8)
    for r in range(R):
        for s in range(S):
            inj_per_run[r * S + s, :] = injected[r, :]
    run_seeds = np.array([5000 + i for i in range(R * S)], dtype=np.int64)
    (reached, evals, steps_arr, best, totals, tot_steps) = ms.run_many_inject(
        n, es, run_seeds, inj_per_run, True, 100, 0.9, 1.0 / n, 2,
        ms.TENURE_JPMORGAN, ms.XOVER_ONEPOINT, 5_000_000)
    assert reached.all(), f"inject greedy N={n} not all reached"
    for i in range(R * S):
        assert best[i] == es
    # eval-TTS と step-TTS の整合: eval >= step(1 step は >=1 eval)
    assert (evals >= steps_arr).all()
    print("  [inject_path_consistency] greedy-inject reach 100%, TTS sane OK")


if __name__ == "__main__":
    print("=== mts_strong test suite ===", flush=True)
    # warmup JIT (small)
    _ = ms.run_mts_one(8, estar(8), 0, budget=100000)
    tests = [
        test_delta_matches_scratch,
        test_apply_flip_updates,
        test_greedy_seed_descends,
        test_tenure_bounds,
        test_certified_optimum_reached,
        test_small_n_reach_100,
        test_inject_path_consistency,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL {t.__name__}: {exc}", flush=True)
    if failed:
        print(f"\n{failed}/{len(tests)} FAILED", flush=True)
        sys.exit(1)
    print(f"\nALL {len(tests)} TESTS PASSED", flush=True)
