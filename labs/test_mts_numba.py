"""mts_numba.py の検証(numba 版が reference と一致するか)。

検証 1: LABS core bit-exact。numba energy/ΔE/flip-update が labs_core.energy /
        LABSState と完全一致(ランダム列・ランダム flip 列、N=2..40)。
検証 2: TabuSearch sanity。小 N (11,13,20,24) で numba MTS が E* に reached。

実行: /root/miniconda3/bin/python test_mts_numba.py
"""

import random
import sys

import numpy as np

from labs_core import LABSState, autocorrelations, energy
from labs_optima import estar
import mts_numba as mn


def test_core_bit_exact():
    """numba energy / ΔE / flip-update が labs_core と bit-exact。"""
    rng = random.Random(12345)
    for n in range(2, 41):
        for _ in range(20):
            pys = [rng.choice((1, -1)) for _ in range(n)]
            s = np.array(pys, dtype=np.int8)
            # energy 一致
            assert int(mn.energy_of(s)) == energy(pys), \
                f"energy mismatch N={n}"
            # autocorr 一致
            cnb = mn.autocorr(s)
            cpy = autocorrelations(pys)
            assert list(cnb[1:]) == cpy[1:], f"autocorr mismatch N={n}"

            st = LABSState(pys)
            c = mn.autocorr(s).copy()
            for _ in range(3 * n):
                j = rng.randrange(n)
                de_pred_py = st.energy_delta_flip(j)
                de_pred_nb = int(mn.delta_flip(s, c, j))
                assert de_pred_nb == de_pred_py, \
                    f"delta mismatch N={n} j={j}: nb={de_pred_nb} py={de_pred_py}"
                de_real_py = st.flip(j)
                de_real_nb = int(mn.apply_flip(s, c, j))
                assert de_real_nb == de_real_py, \
                    f"flip delta mismatch N={n} j={j}"
                # C 配列 drift なし
                assert list(c[1:]) == st.c[1:], f"C drift N={n} j={j}"
                # s 一致
                assert list(s) == st.s, f"s drift N={n} j={j}"


def test_involution():
    """同位置 2 回 flip で energy 不変(numba)。"""
    rng = np.random.default_rng(999)
    for n in range(2, 30):
        s = rng.choice(np.array([1, -1], dtype=np.int8), size=n)
        c = mn.autocorr(s)
        e0 = int(mn.energy_from_c(c))
        for _ in range(50):
            j = rng.integers(0, n)
            mn.apply_flip(s, c, j)
            mn.apply_flip(s, c, j)
            assert int(mn.energy_from_c(c)) == e0, f"involution N={n}"


def test_tabu_reaches_small():
    """小 N で MTS が E* に reached。複数 seed のうち十分到達すること。"""
    for n in (11, 13, 20, 24):
        es = estar(n)
        reached_any = 0
        for seed in range(8):
            res = mn.run_mts_one(n, es, seed, budget=5_000_000)
            assert res["best_energy"] >= es, \
                f"N={n} best {res['best_energy']} < E* {es} (E* wrong?)"
            reached_any += int(res["reached"])
        assert reached_any >= 6, \
            f"N={n}: only {reached_any}/8 reached E*={es}"


def test_pool_identity_with_inject():
    """同一性テスト(C3 仕様 b)。

    pool の K 本すべてを同一ベクトル v にした run_many_pool と、inj=v の
    run_many_inject(use_inject=True) が、同じ run_seed で eval/step/reached が
    完全一致すること。両経路とも初期集団の組み立て中に RNG を消費しないため、
    初期集団が同一なら以降の乱数消費が bit-identical になる(その証明)。
    """
    K = 100
    for n in (8, 11, 13):
        es = estar(n)
        # 注入ベクトル v(replicate ごとに 1 本; ここでは固定の擬似ランダム列)
        rng = np.random.default_rng(2024 + n)
        R = 3
        S = 4
        run_seeds = np.array(
            [n * 10_000_000 + r * 100_000 + s
             for r in range(R) for s in range(S)],
            dtype=np.int64)

        # 各 replicate r 用の v[r]
        vs = rng.choice(np.array([1, -1], dtype=np.int8), size=(R, n))

        # --- inject 経路: injected_per_run[i] = v[i//S] ---
        inj_per_run = np.empty((R * S, n), dtype=np.int8)
        for r in range(R):
            for s in range(S):
                inj_per_run[r * S + s, :] = vs[r, :]
        (rc_i, ev_i, st_i, be_i, tt_i, _d) = mn.run_many_inject(
            n, es, run_seeds, inj_per_run, True,
            K, 0.9, 1.0 / n, 2, 50, 10, 5_000_000)

        # --- pool 経路: pool の K 本すべてを v[r] にする ---
        pools = np.empty((R, K, n), dtype=np.int8)
        for r in range(R):
            for idx in range(K):
                pools[r, idx, :] = vs[r, :]
        rep_idx = np.array(
            [r for r in range(R) for s in range(S)], dtype=np.int64)
        (rc_p, ev_p, st_p, be_p, tt_p, _d2) = mn.run_many_pool(
            n, es, run_seeds, pools, rep_idx,
            K, 0.9, 1.0 / n, 2, 50, 10, 5_000_000)

        assert list(rc_i) == list(rc_p), f"reached mismatch N={n}"
        assert list(ev_i) == list(ev_p), f"eval-TTS mismatch N={n}"
        assert list(st_i) == list(st_p), f"step-TTS mismatch N={n}"
        assert list(be_i) == list(be_p), f"best mismatch N={n}"
        assert list(tt_i) == list(tt_p), f"total mismatch N={n}"


def test_pool_c3_reaches_small():
    """C3 (相異なる greedy プール) が小 N で certified optimum に到達(仕様 c)。"""
    K = 100
    for n in (11, 13):
        es = estar(n)
        R = 2
        S = 8
        gen_seeds = np.array(
            [n * 5_000_000 + 900_000 + r for r in range(R)], dtype=np.int64)
        pools, pool_e, pool_fl = mn.gen_pool_per_replicate(n, K, gen_seeds)
        run_seeds = np.array(
            [n * 10_000_000 + r * 100_000 + s
             for r in range(R) for s in range(S)],
            dtype=np.int64)
        rep_idx = np.array(
            [r for r in range(R) for s in range(S)], dtype=np.int64)
        (reached, evals, steps_arr, best, totals, _d) = mn.run_many_pool(
            n, es, run_seeds, pools, rep_idx,
            K, 0.9, 1.0 / n, 2, 50, 10, 5_000_000)
        # best が E* を下回らない(E* 妥当性)+ 十分な run が reached
        assert int(best.min()) >= es, \
            f"N={n} best {int(best.min())} < E* {es} (E* wrong?)"
        assert int(reached.sum()) >= 6, \
            f"N={n}: only {int(reached.sum())}/{R * S} reached E*={es}"


def run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as ex:
            failed += 1
            print(f"  FAIL  {t.__name__}: {ex}")
        except Exception as ex:  # noqa
            failed += 1
            print(f"  ERROR {t.__name__}: {type(ex).__name__}: {ex}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
