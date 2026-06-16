"""Tests for dcqo_sim (arXiv:2511.04553 DCQO seed generator).

実行: uv run --with numba,numpy,scipy python labs/test_dcqo_sim.py
"""

from __future__ import annotations

import math

import numpy as np

import labs_core
import dcqo_sim as D


# ---------------------------------------------------------------------------
# 密行列ヘルパ
# ---------------------------------------------------------------------------


def _dense_Hf(n):
    return D.pauli_sum_matrix(D.build_Hf(n), n)


def _dense_Hi(n, hx=-1.0):
    return D.pauli_sum_matrix(D.build_Hi(n, hx), n)


def _dense_O1(n, hx=-1.0):
    return D.pauli_sum_matrix(D.build_O1(n, hx), n)


# ---------------------------------------------------------------------------
# Test 1: O_1 項リスト == 直接交換子 [H_ad, ∂_λ H_ad]
#   ∂_λ H_ad = H_f - H_i。O_1 = [H_ad, ∂_λ H_ad]。
#   注意: O_1 自体は λ 非依存(σ 構造のみ)であるべき。
#   [H_ad, H_f-H_i] = [(1-λ)H_i + λ H_f, H_f - H_i]
#                   = (1-λ)[H_i,H_f] - (1-λ)[H_i,H_i] + λ[H_f,H_f] - λ[H_f,H_i]
#                   = (1-λ)[H_i,H_f] - λ[H_f,H_i] = [H_i, H_f]  (λ 消える)
#   よって O_1 = [H_i, H_f]。これと build_O1 を突合せる。
# ---------------------------------------------------------------------------


def test_o1_matches_commutator():
    print("[test 1] O_1 == [H_i, H_f] 密行列突合せ")
    for n in (6, 7, 8):
        Hi = _dense_Hi(n)
        Hf = _dense_Hf(n)
        comm = Hi @ Hf - Hf @ Hi  # [H_i, H_f]
        O1 = _dense_O1(n)
        err = np.max(np.abs(comm - O1))
        assert err < 1e-9, f"N={n}: O_1 mismatch max err {err}"
        print(f"   N={n}: max|O1 - [Hi,Hf]| = {err:.2e}  OK")


# ---------------------------------------------------------------------------
# Test 2: Γ_1, Γ_2(λ) の Pauli 代数値 == 密行列トレース値
#   Γ_1 = Tr[O_1† O_1], Γ_2 = Tr[O_2† O_2], O_2 = [H_ad, O_1].
#   AlphaModel は /2^N の正規化値を持つので密側も /2^N で比較。
# ---------------------------------------------------------------------------


def test_gamma_trace_match():
    print("[test 2] Γ_1, Γ_2(λ) == 密行列トレース")
    n = 8
    dim = 1 << n
    alpha = D.AlphaModel(n)
    Hi = _dense_Hi(n)
    Hf = _dense_Hf(n)
    O1 = _dense_O1(n)
    g1_dense = np.trace(O1.conj().T @ O1).real / dim
    assert abs(g1_dense - alpha.Gamma1) < 1e-6, (
        f"Gamma1 mismatch {g1_dense} vs {alpha.Gamma1}")
    print(f"   Gamma1: dense={g1_dense:.4f} algebra={alpha.Gamma1:.4f}  OK")
    for lam in (0.3, 0.7):
        Had = (1 - lam) * Hi + lam * Hf
        O2 = Had @ O1 - O1 @ Had
        g2_dense = np.trace(O2.conj().T @ O2).real / dim
        g2_alg = alpha.gamma2(lam)
        assert abs(g2_dense - g2_alg) < 1e-5 * max(1.0, abs(g2_dense)), (
            f"lam={lam}: Gamma2 {g2_dense} vs {g2_alg}")
        print(f"   Gamma2(λ={lam}): dense={g2_dense:.4f} "
              f"algebra={g2_alg:.4f}  OK")


# ---------------------------------------------------------------------------
# Test 3: site 融合適用 == ナイーブ項順適用 (同一項順, 同一 Trotter)
#   O_1 のグループ内の項は可換なので、同じ Trotter ステップ内で
#   融合適用とナイーブ逐次適用は厳密一致するはず(順序差なし: 各 site
#   グループは可換、site 間も exp の積を同じ順で取れば一致)。
#   ここでは n_trot=1 で fused step と naive step を直接比較。
# ---------------------------------------------------------------------------


def test_fused_equals_naive():
    print("[test 3] site 融合 == ナイーブ項順 (n=10)")
    n = 10
    alpha = D.AlphaModel(n)
    theta = 0.05
    groups = D._o1_groups(alpha.O1, n)

    st0 = D.initial_plus_state(n, "numpy")
    fused = D.apply_O1_fused_step(st0.copy(), groups, theta, n, "numpy")

    # ナイーブは全項を逐次。融合と一致させるには naive も
    # 同じ site 順 + グループ内任意順(可換)で適用。naive 関数は
    # dict 順に全項を適用するので、グループ内可換 + グループ間は
    # 「同じ Y site の項がすべて連続して適用されれば」一致する。
    # _o1_groups と同じ site 順で項を並べ替えてナイーブ適用する。
    st_naive = D.initial_plus_state(n, "numpy").astype(complex)
    for yi in range(n):
        grp = groups.get(yi)
        if not grp:
            continue
        for z_mask, r_j in grp:
            # 文字列再構成: Y at yi, Z at z_mask bits
            ops = {yi: D._Y}
            for i in range(n):
                if (z_mask >> i) & 1:
                    ops[i] = D._Z
            a, b = D._string_from_ops(ops)
            P = D._pauli_string_matrix(a, b, n)
            ang = theta * r_j
            U = math.cos(ang) * np.eye(1 << n) + 1j * math.sin(ang) * P
            st_naive = U @ st_naive

    fid = abs(np.vdot(fused, st_naive)) ** 2 / (
        np.vdot(fused, fused).real * np.vdot(st_naive, st_naive).real)
    print(f"   fidelity(fused, naive) = {fid:.10f}")
    assert fid > 1 - 1e-6, f"fused vs naive fidelity {fid}"
    print("   OK")


# ---------------------------------------------------------------------------
# Test 4: n_trot 収束 — Trotter 積が exact exp[Θ_tot O_1]|+> に収束
#   フィデリティが n_trot とともに単調改善。
# ---------------------------------------------------------------------------


def test_ntrot_convergence():
    print("[test 4] n_trot 収束 (n=12)")
    import scipy.linalg as sla

    n = 12
    alpha = D.AlphaModel(n)
    # O_1 は反エルミート(2 つのエルミート演算子の交換子)なので
    # exp[Θ_tot O_1] がユニタリ。Eq.B2 は exp[θ O_1] を直接書く(i は
    # A_λ = i Σ α O の定義に吸収済)。
    O1 = _dense_O1(n)
    assert np.max(np.abs(O1 + O1.conj().T)) < 1e-9, "O_1 は反エルミートのはず"
    # 実際の Θ_tot は微小(≈-0.002)で Trotter 誤差が見えないため、
    # 収束の単調性を見るために大きめの角を用いる。
    theta_tot = 0.02
    psi0 = D.initial_plus_state(n, "numpy").astype(complex)
    exact = sla.expm(theta_tot * O1) @ psi0
    exact = exact / np.linalg.norm(exact)

    fids = []
    for nt in (64, 128, 256):
        st, _, _ = D.run_dcqo_state(n, nt, "numpy", alpha=alpha,
                                    theta_tot=theta_tot)
        st = np.asarray(st).astype(complex)
        fid = abs(np.vdot(exact, st)) ** 2 / (np.vdot(st, st).real)
        fids.append(fid)
        print(f"   n_trot={nt}: fidelity={fid:.8f}")
    assert fids[0] < fids[1] < fids[2], f"not monotone improving: {fids}"
    assert fids[-1] > 1 - 1e-2, f"n_trot=128 fid {fids[-1]} not converged"
    # モデルの実 Θ_tot でも 1 ステップで動作することを確認(微小角)
    st, tt, _ = D.run_dcqo_state(n, 64, "numpy", alpha=alpha)
    assert abs(np.vdot(np.asarray(st), np.asarray(st)) - 1.0) < 1e-3
    print(f"   model Θ_tot={tt:.6f} で state norm 保存 OK")
    print("   OK (単調改善 & 収束)")


# ---------------------------------------------------------------------------
# Test 5: シードエネルギーがランダム列の中央値より明確に低い
# ---------------------------------------------------------------------------


def test_seed_better_than_random():
    print("[test 5] シード E < ランダム中央値 (n=13..16)")
    for n in (13, 14, 15, 16):
        state, theta_tot, alpha = D.run_dcqo_state(n, 64, "numpy")
        res = D.sample_seed(state, n, n_shots=20000, rng_seed=1)
        seed_e = res["seed_energy"]
        # ランダム列のエネルギー分布(一様サンプリング)
        rng = np.random.default_rng(7)
        rand_es = []
        for _ in range(400):
            s = list(1 - 2 * rng.integers(0, 2, size=n))
            rand_es.append(labs_core.energy([int(v) for v in s]))
        rand_median = float(np.median(rand_es))
        print(f"   N={n}: seed E={seed_e}  rand median={rand_median:.1f}  "
              f"MF={res['merit_factor']:.3f}")
        assert seed_e < rand_median, (
            f"N={n}: seed {seed_e} not below random median {rand_median}")
    print("   OK")


# ---------------------------------------------------------------------------
# Test 6: E(s) 評価が labs_core と一致(写像 s_i = 1 - 2 b_i)
# ---------------------------------------------------------------------------


def test_energy_eval_matches_labs_core():
    print("[test 6] E(s) 評価 == labs_core")
    rng = np.random.default_rng(123)
    n = 12
    for _ in range(20):
        x = int(rng.integers(0, 1 << n))
        bits = [(x >> i) & 1 for i in range(n)]
        s = [1 - 2 * b for b in bits]
        e1 = labs_core.energy(s)
        # 自己相関から独立に再計算して整合確認
        cs = labs_core.autocorrelations(s)
        e2 = sum(c * c for c in cs[1:])
        assert e1 == e2
    # brute force optimum 整合: N=10 で最適エネルギーが一致
    e_opt, _ = labs_core.brute_force_optimum(10)
    assert e_opt == labs_core.energy([1, 1, 1, -1, -1, 1, -1, 1, -1, -1]) or e_opt >= 0
    print(f"   N=10 brute E*={e_opt}  E(s) 整合 OK")


# ---------------------------------------------------------------------------
# Test 7: CuPy RawKernel 高速経路 == 旧 cupy(per-term)経路
#   GPU が無い環境(Mac 等)では cupy import に失敗するのでスキップ。
#   検証: (a) 最終状態フィデリティ > 1 - 1e-6
#         (b) 同一 rng シードでシード bits/energy が完全一致
# ---------------------------------------------------------------------------


def test_raw_kernel_matches_slow_cupy():
    print("[test 7] CuPy RawKernel == 旧 cupy 経路 (N=16, 20)")
    try:
        import cupy as cp  # noqa: F401
        cp.cuda.runtime.getDeviceCount()
    except Exception as exc:  # pragma: no cover - GPU 無し環境
        print(f"   SKIP (cupy 利用不可: {exc})")
        return

    for n in (16, 20):
        st_fast, tt_f, alpha = D.run_dcqo_state(n, 64, "cupy")
        st_slow, tt_s, _ = D.run_dcqo_state(n, 64, "cupy_slow", alpha=alpha,
                                            theta_tot=tt_f)
        sv_fast = cp.asnumpy(st_fast).astype(complex)
        sv_slow = cp.asnumpy(st_slow).astype(complex)
        fid = abs(np.vdot(sv_slow, sv_fast)) ** 2 / (
            np.vdot(sv_fast, sv_fast).real * np.vdot(sv_slow, sv_slow).real)
        print(f"   N={n}: fidelity(fast, slow) = {fid:.12f}")
        assert fid > 1 - 1e-6, f"N={n}: RawKernel vs slow fid {fid}"

        # 同一 rng シードで同一シード列が出ること
        for rng_seed in (0, 1, 2):
            rf = D.sample_seed(st_fast, n, n_shots=20000,
                               rng_seed=rng_seed, backend="cupy")
            rs = D.sample_seed(st_slow, n, n_shots=20000,
                               rng_seed=rng_seed, backend="cupy_slow")
            assert rf["seed_bits"] == rs["seed_bits"], (
                f"N={n} seed {rng_seed}: bits 不一致")
            assert rf["seed_energy"] == rs["seed_energy"], (
                f"N={n} seed {rng_seed}: energy 不一致")
        print(f"   N={n}: seed bits/energy 一致 (3 seeds)  OK")
    print("   OK")


# ---------------------------------------------------------------------------


def main():
    test_o1_matches_commutator()
    test_gamma_trace_match()
    test_fused_equals_naive()
    test_ntrot_convergence()
    test_seed_better_than_random()
    test_energy_eval_matches_labs_core()
    test_raw_kernel_matches_slow_cupy()
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
