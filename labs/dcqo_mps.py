"""DCQO seed generator for LABS (arXiv:2511.04553) — MPS simulator (N>37).

正本仕様: results/labs_dcqo_spec_20260612.md
正本実装(statevector, 検証済み): labs/dcqo_sim.py

このモジュールは dcqo_sim.py の statevector エンジンを N>37(状態ベクトルが
VRAM/RAM に乗らない領域)へ拡張する MPS(行列積状態)版。物理量・代数は
**dcqo_sim.py から import して再利用**する(O_1 項リスト, AlphaModel,
Θ_tot, グループ化, labs_core エネルギー評価)。MPS 固有なのは

  (a) bond-2 MPO 厳密表現での各項適用
      O_1 = i Σ_j r_j P_j, P_j = (Y at one site) ⊗ (Z at several sites)。
      exp[θ r_j P_j] = cos(θ r_j) I + i sin(θ r_j) P_j(P_j はエルミート,
      固有値 ±1)。これは span [lo..hi] 上の **ボンド次元 2 の MPO** で厳密。
      各サイトのテンソル W[bl,br,p_out,p_in]:
        左端  : [[ cosα·I ,  i sinα·op ]]
        中間  : diag(I, op)
        右端  : [[ I ], [ op ]]^T
      端のスカラー cosα / i sinα を左端に畳む。
  (b) MPS への zip(物理脚 contract)→ variational 圧縮。既定は直交中心追跡
      (mode="center"): 各項適用後に中心を窓 [lo..hi] へ移し局所 SVD 切断。
      環境が正準なので真の Schmidt 切断、かつ全鎖 canonicalize を回避。
      mode="global" は全鎖 right_canonicalize+SVD(正本参照, 低速)。
  (c) MPS からの完全サンプリング(逐次条件付き測定, O(N χ²)/shot)。

サイト規約: site 0 を MPS の左端テンソルとする。dcqo_sim の statevector は
site i = ビット i(LSB)で振幅を並べるので、MPS の dense 展開(site0 を最上位)
とは bit 反転の置換で対応する(検証コードのみで使用)。

【重要な経験的知見(検証で判明)】
  DCQO 状態は **弱く傾いた積状態ではない**。Θ_tot は微小(N=16 で ≈-0.0016)
  だが O_1 は重み≤4 の非可換 Pauli を数千項持ち、その積が体積則的な
  エンタングルメントを生む。中央カットの厳密 Schmidt スペクトルでは、状態
  フィデリティ 1e-2 を得るのに必要な χ が N で概ね線形に増加する
  (N=12→17, 16→42, 18→66, 20→109)。よって固定 χ で全状態を忠実に表すことは
  N≳16 で不可能。
  しかし **シード(=最低エネルギービット列)とエネルギー分布は truncation に
  頑健**: 低エネルギー裾の支配的振幅は小 χ でも保たれ、最適到達数は χ=8 でも
  SV と一致、分布中央値は中程度の χ で SV に収束する(検証 test 参照)。
  本モジュールの用途はこの「シード生成」であり、全状態忠実再現ではない。

CLI:
  python labs/dcqo_mps.py --n 47 --chi 32 --ntrot 8 --shots 100000 \
      --replicates 50 --out out.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, List, Tuple

import numpy as np

import labs_core
import labs_optima
import dcqo_sim as D


def _robust_svd(M):
    """full_matrices=False の SVD。LAPACK gesdd の非収束(特に macOS Accelerate
    で発生する LinAlgError: SVD did not converge)に対し、gesvd ドライバ→微小
    ジッタ再試行へフォールバックする。数値的には同一の分解(ドライバ違いのみ)。
    """
    try:
        return np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        pass
    try:
        import scipy.linalg as sla
        return sla.svd(M, full_matrices=False, lapack_driver="gesvd")
    except Exception:
        pass
    # 最終手段: 相対 1e-12 のジッタを足して gesdd 再試行(切断には無影響)
    scale = float(np.abs(M).max()) or 1.0
    J = (np.random.default_rng(0).standard_normal(M.shape) * (1e-12 * scale))
    if np.iscomplexobj(M):
        J = J + 1j * np.random.default_rng(1).standard_normal(M.shape) * (1e-12 * scale)
    return np.linalg.svd(M + J, full_matrices=False)


# ---------------------------------------------------------------------------
# 1-qubit Pauli
# ---------------------------------------------------------------------------
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_I = np.eye(2, dtype=complex)


# ---------------------------------------------------------------------------
# MPS は list[np.ndarray]、各テンソル A[i] は shape (Dl, 2, Dr)。
# site 0 が左端(Dl=1)、site n-1 が右端(Dr=1)。
# 状態振幅 ψ(x_0,…,x_{n-1}) = A0[:,x0,:] A1[:,x1,:] … A_{n-1}[:,x_{n-1},:]。
# ---------------------------------------------------------------------------


def plus_mps(n: int) -> List[np.ndarray]:
    """|+>^⊗N の積状態 MPS(全ボンド 1)。"""
    t = np.zeros((1, 2, 1), dtype=complex)
    t[0, 0, 0] = 1.0 / math.sqrt(2.0)
    t[0, 1, 0] = 1.0 / math.sqrt(2.0)
    return [t.copy() for _ in range(n)]


def mps_to_dense(mps: List[np.ndarray]) -> np.ndarray:
    """MPS を密ベクトルへ(小 N 検証専用)。index は site0 を最上位ビットとする。"""
    M = mps[0][0]  # (2, Dr)
    for i in range(1, len(mps)):
        M = np.tensordot(M, mps[i], axes=([1], [0])).reshape(-1, mps[i].shape[2])
    return M[:, 0]


def _term_mpo(yi: int, z_sites: frozenset, alpha: float, lo: int, hi: int):
    """exp[i alpha P_j] の bond-2 MPO テンソル列(span [lo..hi])。

    P_j = Y_{yi} ⊗ Π_{k∈z_sites} Z_k。span 内の他サイトは I。
    exp[i alpha P_j] = cos(alpha) I + i sin(alpha) P_j。
    """
    c = math.cos(alpha)
    s = math.sin(alpha)
    L = hi - lo + 1
    Ws = []
    for k in range(L):
        site = lo + k
        op = _Y if site == yi else (_Z if site in z_sites else _I)
        if L == 1:
            W = np.zeros((1, 1, 2, 2), dtype=complex)
            W[0, 0] = c * _I + 1j * s * op
        elif k == 0:
            W = np.zeros((1, 2, 2, 2), dtype=complex)
            W[0, 0] = c * _I
            W[0, 1] = 1j * s * op
        elif k == L - 1:
            W = np.zeros((2, 1, 2, 2), dtype=complex)
            W[0, 0] = _I
            W[1, 0] = op
        else:
            W = np.zeros((2, 2, 2, 2), dtype=complex)
            W[0, 0] = _I
            W[1, 1] = op
        Ws.append(W)
    return Ws


def apply_term(mps: List[np.ndarray], yi: int, z_sites: frozenset, alpha: float):
    """span [lo..hi] の各サイトテンソルに bond-2 MPO を zip(物理脚 contract)。

    new[Dl,bl, p_out, Dr,br] = Σ_{p_in} A[Dl,p_in,Dr] W[bl,br,p_out,p_in]
    → reshape (Dl*bl, 2, Dr*br)。ボンドは MPS-major / MPO-minor で連結。
    """
    span_sites = [yi] + list(z_sites)
    lo = min(span_sites)
    hi = max(span_sites)
    Ws = _term_mpo(yi, z_sites, alpha, lo, hi)
    for k, W in enumerate(Ws):
        A = mps[lo + k]
        Dl, _, Dr = A.shape
        bl, br, _, _ = W.shape
        mps[lo + k] = np.einsum("dpe,bcqp->dbqec", A, W).reshape(Dl * bl, 2, Dr * br)


def right_canonicalize(mps: List[np.ndarray]) -> None:
    """R→L の LQ 掃引で site 1..n-1 を right-canonical 化(state 保存)。"""
    for k in range(len(mps) - 1, 0, -1):
        A = mps[k]
        Dl, d, Dr = A.shape
        # mat = L Q (LQ 分解 = qr of transpose)
        Qt, Rt = np.linalg.qr(A.reshape(Dl, d * Dr).T)
        mps[k] = Qt.T.reshape(-1, d, Dr)
        mps[k - 1] = np.tensordot(mps[k - 1], Rt.T, axes=([2], [0]))


def compress_LR(mps: List[np.ndarray], max_bond: int, cutoff: float) -> float:
    """L→R の SVD 掃引で各ボンドを切断。返り値は最大相対切断 weight(誤差目安)。

    入力は right-canonical を前提(各 SVD の特異値が真の Schmidt 値)。
    """
    max_drop = 0.0
    for k in range(len(mps) - 1):
        A = mps[k]
        Dl, d, Dr = A.shape
        U, Sv, Vh = _robust_svd(A.reshape(Dl * d, Dr))
        if Sv[0] > 0:
            keep = int((Sv > cutoff * Sv[0]).sum())
        else:
            keep = 1
        r = max(1, min(keep, max_bond))
        if r < len(Sv):
            dropped = float((Sv[r:] ** 2).sum() / (Sv ** 2).sum())
            max_drop = max(max_drop, dropped)
        U = U[:, :r]
        Sv = Sv[:r]
        Vh = Vh[:r]
        mps[k] = U.reshape(Dl, d, r)
        mps[k + 1] = np.tensordot(np.diag(Sv) @ Vh, mps[k + 1], axes=([1], [0]))
    return max_drop


# ---------------------------------------------------------------------------
# 直交中心追跡型の variational 圧縮(高速・厳密切断)
#
# 不変条件: site < center は left-canonical、site > center は right-canonical。
# 環境が正準なので各ボンド SVD の特異値は真の Schmidt 値 → 切断は variational
# 最適。中心移動は QR 1 回/サイトで安価。項適用後の局所掃引のみを行い、全鎖
# canonicalize を回避する。compress_LR / right_canonicalize の組と数値一致する
# (test_dcqo_mps と _val_center.py で検証)。
# ---------------------------------------------------------------------------


def _move_center_left(mps, frm, to):
    """直交中心を frm から to(<frm)へ移動(QR, 切断なし)。"""
    for k in range(frm, to, -1):
        A = mps[k]
        Dl, d, Dr = A.shape
        Qt, Rt = np.linalg.qr(A.reshape(Dl, d * Dr).T)
        mps[k] = Qt.T.reshape(-1, d, Dr)
        mps[k - 1] = np.tensordot(mps[k - 1], Rt.T, axes=([2], [0]))


def _move_center_right(mps, frm, to):
    """直交中心を frm から to(>frm)へ移動(QR, 切断なし)。"""
    for k in range(frm, to):
        A = mps[k]
        Dl, d, Dr = A.shape
        Q, R = np.linalg.qr(A.reshape(Dl * d, Dr))
        mps[k] = Q.reshape(Dl, d, -1)
        mps[k + 1] = np.tensordot(R, mps[k + 1], axes=([1], [0]))


def apply_term_canonical(mps, yi, z_sites, alpha, center, max_bond, cutoff):
    """中心追跡型: 中心を lo へ移動 → zip → [lo..hi] を 2 方向 SVD 切断。

    呼び出し前不変条件: 直交中心が `center`。site<center は left-canonical、
    site>center は right-canonical。返り値: (new_center, max_drop)。
    """
    span = [yi] + list(z_sites)
    lo, hi = min(span), max(span)
    # 中心を lo へ。lo<center なら左へ、lo>center なら右へ移動。
    if center > lo:
        _move_center_left(mps, center, lo)
    elif center < lo:
        _move_center_right(mps, center, lo)
    # ここで中心は lo。site<lo は left-canonical、site>=lo は right-canonical。
    apply_term(mps, yi, z_sites, alpha)  # [lo..hi] を zip(物理脚 contract)
    # site<lo は left-canonical のまま、site>hi は right-canonical のまま。
    # [lo..hi] を L→R SVD 切断で中心を hi へ。各 SVD は左 left-canonical /
    # 右 right-canonical 環境なので真の Schmidt 切断。
    max_drop = 0.0
    for k in range(lo, hi):
        A = mps[k]
        Dl, d, Dr = A.shape
        U, Sv, Vh = _robust_svd(A.reshape(Dl * d, Dr))
        keep = int((Sv > cutoff * Sv[0]).sum()) if Sv[0] > 0 else 1
        r = max(1, min(keep, max_bond))
        if r < len(Sv):
            max_drop = max(max_drop, float((Sv[r:] ** 2).sum() / (Sv ** 2).sum()))
        U = U[:, :r]; Sv = Sv[:r]; Vh = Vh[:r]
        mps[k] = U.reshape(Dl, d, r)
        mps[k + 1] = np.tensordot(np.diag(Sv) @ Vh, mps[k + 1], axes=([1], [0]))
    return hi, max_drop


def mps_norm(mps: List[np.ndarray]) -> float:
    """<ψ|ψ>^{1/2}(左環境テンソルを左→右に縮約)。"""
    E = np.ones((1, 1), dtype=complex)  # E[a', a]
    for A in mps:
        T = np.tensordot(E, A, axes=([1], [0]))  # (a', p, b)
        E = np.tensordot(A.conj(), T, axes=([0, 1], [0, 1]))  # (b', b)
    return math.sqrt(abs(E[0, 0].real))


# ---------------------------------------------------------------------------
# DCQO 状態の構築(MPS)
# ---------------------------------------------------------------------------


def run_dcqo_mps(
    n: int,
    n_trot: int = 8,
    chi: int = 32,
    cutoff: float = 1e-12,
    compress_every: int = 1,
    mode: str = "center",
    alpha: "D.AlphaModel" = None,
    theta_tot: float = None,
    verbose: bool = False,
):
    """|+>^⊗N に Eq.B2 Trotter 積を MPS で適用。

    O_1 = i Σ_j r_j P_j を Y 位置でグループ化(dcqo_sim._o1_groups と同一構造)。
    各 Trotter ステップで全項 exp[i (θ_step r_j) P_j] を順に適用し、ボンド爆発を
    防ぐため圧縮する。圧縮は **variational(真の Schmidt 値)切断**。

    mode="center"(既定・高速): 直交中心を追跡し、各項適用後に中心を窓 [lo..hi]
        へ移動して局所 SVD 切断(apply_term_canonical)。環境が正準なので切断は
        variational 最適、かつ全鎖 canonicalize を回避し O(span+|Δcenter|)/項。
    mode="global"(検証用・低速): compress_every 項ごとに全鎖
        right_canonicalize + compress_LR。center モードと数値一致する正本参照。

    返り値: (mps, theta_tot, alpha_model, info)
    """
    if alpha is None:
        alpha = D.AlphaModel(n)
    if theta_tot is None:
        theta_tot = alpha.theta_tot()
    groups = D._o1_groups(alpha.O1, n)
    theta_step = theta_tot / n_trot

    # (yi, z_sites_frozenset, r_j) の平坦リストを前計算
    flat: List[Tuple[int, frozenset, float]] = []
    for yi in range(n):
        grp = groups.get(yi)
        if not grp:
            continue
        for z_mask, r_j in grp:
            z_sites = frozenset(i for i in range(n) if (z_mask >> i) & 1)
            flat.append((yi, z_sites, r_j))

    mps = plus_mps(n)
    cnt = 0
    max_drop = 0.0
    center = 0  # 初期 |+>^N は全サイト積 → 任意のサイトを中心と見なせる(全 right-canonical)
    t0 = time.time()
    total = n_trot * len(flat)
    # 進捗 print は「時間基準ハートビート」: 直近 print から HEARTBEAT 秒経過したら
    # 必ず出す(χ が大きく 1 項が重くても print 間隔が空かない=hung と区別できる)。
    HEARTBEAT = 20.0
    last_report = t0
    for step in range(n_trot):
        for (yi, z_sites, r_j) in flat:
            if mode == "center":
                center, md = apply_term_canonical(
                    mps, yi, z_sites, theta_step * r_j, center, chi, cutoff)
                max_drop = max(max_drop, md)
                cnt += 1
            else:
                apply_term(mps, yi, z_sites, theta_step * r_j)
                cnt += 1
                if cnt % compress_every == 0:
                    right_canonicalize(mps)
                    max_drop = max(max_drop, compress_LR(mps, chi, cutoff))
            now = time.time()
            if verbose and now - last_report >= HEARTBEAT:
                mb = max(t.shape[2] for t in mps)
                el = now - t0
                frac = cnt / total
                eta = el / frac - el if frac > 0 else 0.0
                print(
                    f"   [mps build] step {step + 1}/{n_trot}  "
                    f"{cnt}/{total} terms ({100 * frac:.1f}%)  bond={mb}/{chi}  "
                    f"max_drop={max_drop:.1e}  elapsed={el:.0f}s  ETA={eta:.0f}s",
                    flush=True,
                )
                last_report = now
        if verbose:
            print(f"   [mps build] === Trotter step {step + 1}/{n_trot} done "
                  f"({time.time() - t0:.0f}s) ===", flush=True)
    # 仕上げ圧縮 + 正規化
    right_canonicalize(mps)
    max_drop = max(max_drop, compress_LR(mps, chi, cutoff))
    nrm = mps_norm(mps)
    if nrm > 0:
        mps[0] = mps[0] / nrm
    info = {
        "max_bond": int(max(t.shape[2] for t in mps)),
        "max_drop": float(max_drop),
        "build_time_s": float(time.time() - t0),
        "n_terms_per_step": len(flat),
    }
    return mps, theta_tot, alpha, info


# ---------------------------------------------------------------------------
# MPS からの完全サンプリング(逐次条件付き測定)
#
# site 0 → n-1 の順に測定。left-canonical でない一般 MPS でも、各サイトの
# 条件付き確率は左環境ベクトル L(縮約済み)と右環境(規格化のため
# right-canonical を利用)で計算する。実装は right-canonical MPS を前提と
# し、左から測定値を確定しつつ左ベクトルを更新する標準アルゴリズム。
# ---------------------------------------------------------------------------


def sample_bitstrings(mps: List[np.ndarray], n_shots: int, rng: np.random.Generator):
    """right-canonical MPS から n_shots ビット列をサンプリング。

    返り値: dict{ bit_int(site0=LSB に合わせて変換): count }。
    site i の測定ビット b_i を、dcqo_sim と同じ「site i = ビット i」規約で
    整数化する(x = Σ_i b_i 2^i)。
    """
    n = len(mps)
    # right-canonical を保証(各サイト右側は <ψ|ψ> に寄与 I)
    right_canonicalize(mps)
    nrm = mps_norm(mps)
    if nrm > 0:
        mps[0] = mps[0] / nrm

    # バッチサンプリング: 各 shot 独立に左→右で逐次測定。
    # 左ベクトル L(shot ごと, shape (D,))を持ち、各サイトで
    #   p(b) ∝ || L · A[:,b,:] ||^2
    # を計算してサンプリング、L を更新。
    counts: Dict[int, int] = {}
    # まとめてベクトル化: shot 軸をまとめて持つ。
    # L: (S, D)。初期 D=1。
    S = n_shots
    L = np.ones((S, 1), dtype=complex)
    bits = np.zeros((S, n), dtype=np.int8)
    for i in range(n):
        A = mps[i]  # (Dl, 2, Dr)
        Dl, _, Dr = A.shape
        # cand[b] = L @ A[:,b,:]  -> (S, 2, Dr)
        cand = np.einsum("sd,dbe->sbe", L, A)
        # right-canonical なので site i から右はノルムに寄与 I →
        # 条件付き確率は || cand[b] ||^2 を b で正規化。
        w = np.real(np.einsum("sbe,sbe->sb", cand.conj(), cand))  # (S,2)
        tot = w.sum(axis=1, keepdims=True)
        tot[tot <= 0] = 1.0
        p1 = w[:, 1] / tot[:, 0]
        u = rng.random(S)
        b = (u < p1).astype(np.int8)
        bits[:, i] = b
        # L <- cand[b] / sqrt(w[b])  (条件付き状態を正規化)
        sel = cand[np.arange(S), b, :]  # (S, Dr)
        norm_b = np.sqrt(w[np.arange(S), b])
        norm_b[norm_b <= 0] = 1.0
        L = sel / norm_b[:, None]

    # bits[:, i] は site i のビット。x = Σ_i b_i 2^i(site i = ビット i)。
    pow2 = (1 << np.arange(n)).astype(np.int64)
    xs = (bits.astype(np.int64) * pow2[None, :]).sum(axis=1)
    uniq, cnts = np.unique(xs, return_counts=True)
    for x, c in zip(uniq.tolist(), cnts.tolist()):
        counts[int(x)] = int(c)
    return counts


# ---------------------------------------------------------------------------
# シード抽出(dcqo_sim.sample_seed と同形式の summary を返す)
# ---------------------------------------------------------------------------


def seed_from_counts(counts: Dict[int, int], n: int) -> dict:
    """サンプル counts から argmin E シードと shot 加重エネルギー要約を作る。

    dcqo_sim.sample_seed と同一の出力キー(seed_bits/seed_spins/seed_energy/
    merit_factor/e_min/e_median/e_p10/n_distinct_sampled)。
    """
    best_e = None
    best_x = None
    energies = []
    weights = []
    for x, c in counts.items():
        bits = [(int(x) >> i) & 1 for i in range(n)]
        s = [1 - 2 * b for b in bits]
        e = labs_core.energy(s)
        energies.append(e)
        weights.append(int(c))
        if best_e is None or e < best_e:
            best_e = e
            best_x = x

    bits = [(int(best_x) >> i) & 1 for i in range(n)]
    s = [1 - 2 * b for b in bits]
    mf = labs_core.merit_factor(s)

    energies = np.array(energies)
    weights = np.array(weights)
    order = np.argsort(energies)
    e_sorted = energies[order]
    w_sorted = weights[order]
    cum = np.cumsum(w_sorted)
    total = cum[-1]

    def _quantile(q):
        target = q * total
        idx = int(np.searchsorted(cum, target))
        idx = min(idx, len(e_sorted) - 1)
        return int(e_sorted[idx])

    return {
        "seed_bits": "".join(str(b) for b in bits),
        "seed_spins": s,
        "seed_energy": int(best_e),
        "merit_factor": float(mf),
        "e_min": int(e_sorted[0]),
        "e_median": _quantile(0.5),
        "e_p10": _quantile(0.10),
        "n_distinct_sampled": int(len(counts)),
    }


class _LightAlpha:
    """build_O1 のみを持つ軽量 alpha。

    AlphaModel.__init__ は Θ_tot のために交換子 C_ii=[H_i,O_1], C_if=[H_f,O_1]
    を構築するが、これが N≥41 で O(N^高次)・>10GB の壁になる(>10 分)。MPS 構築が
    実際に必要とするのは alpha.O1(= build_O1、O(N^3) で安価)と スカラ Θ_tot だけ。
    そこで Θ_tot を外部(Mac CPU で別途厳密計算した値)から渡し、交換子をスキップする。
    """

    def __init__(self, n: int, theta_tot: float):
        self.n = n
        self.O1 = D.build_O1(n)
        self._theta_tot = float(theta_tot)
        self.Gamma1 = float("nan")  # 報告用のみ(MPS 構築では未使用)

    def theta_tot(self, *a, **k) -> float:
        return self._theta_tot

    def alpha1(self, lam: float) -> float:
        return float("nan")  # 報告用のみ


def generate_seeds(
    n: int,
    n_trot: int = 8,
    chi: int = 32,
    n_shots: int = 100_000,
    replicates: int = 50,
    cutoff: float = 1e-12,
    compress_every: int = 1,
    mode: str = "center",
    base_rng_seed: int = 0,
    theta_tot: float = None,
    verbose: bool = False,
):
    """MPS を 1 度だけ構築し、shot だけ変えて replicates 個のシードを出す。

    theta_tot を渡すと交換子ベースの AlphaModel をスキップし、build_O1 のみの
    軽量 alpha を使う(大 N の前処理ボトルネック回避)。None なら従来通り厳密計算。
    """
    alpha_in = None
    if theta_tot is not None:
        if verbose:
            print(f"   [precompute] light alpha (build_O1 only), "
                  f"theta_tot={theta_tot:.8e} 外部指定 — 交換子スキップ", flush=True)
        alpha_in = _LightAlpha(n, theta_tot)
        if verbose:
            print(f"   [precompute] build_O1 done, n_terms(O1)={len(alpha_in.O1.terms)}",
                  flush=True)
    mps, theta_tot, alpha, info = run_dcqo_mps(
        n, n_trot=n_trot, chi=chi, cutoff=cutoff,
        compress_every=compress_every, mode=mode,
        alpha=alpha_in, theta_tot=theta_tot, verbose=verbose,
    )
    # サンプリング用に right-canonical & 正規化(sample_bitstrings 内でも実施)
    if verbose:
        print(f"   [mps] build done, sampling {replicates} replicates "
              f"x {n_shots} shots ...", flush=True)
    results = []
    t_samp = time.time()
    for r in range(replicates):
        rng = np.random.default_rng(base_rng_seed + r)
        counts = sample_bitstrings(mps, n_shots, rng)
        res = seed_from_counts(counts, n)
        res["replicate"] = r
        results.append(res)
        # サンプリングも heartbeat: 5 replicate ごと or 最初の数本は毎回
        if verbose and (r < 3 or (r + 1) % 5 == 0 or r == replicates - 1):
            el = time.time() - t_samp
            eta = el / (r + 1) * (replicates - r - 1)
            print(
                f"   [seed {r + 1}/{replicates}] E={res['seed_energy']} "
                f"MF={res['merit_factor']:.3f} e_median={res['e_median']}  "
                f"elapsed={el:.0f}s ETA={eta:.0f}s",
                flush=True,
            )
    return {
        "n": n,
        "n_trot": n_trot,
        "chi": chi,
        "cutoff": cutoff,
        "n_shots": n_shots,
        "engine": "mps",
        "theta_tot": float(theta_tot),
        "alpha1_half": float(alpha.alpha1(0.5)),
        "Gamma1": float(alpha.Gamma1),
        "mps_info": info,
        "seeds": results,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description="DCQO LABS seed generator (MPS)")
    ap.add_argument("--n", type=int, default=47)
    ap.add_argument("--chi", type=int, default=32)
    ap.add_argument("--ntrot", type=int, default=8)
    ap.add_argument("--shots", type=int, default=100_000)
    ap.add_argument("--replicates", type=int, default=50)
    ap.add_argument("--cutoff", type=float, default=1e-12)
    ap.add_argument("--compress-every", type=int, default=1)
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--theta-tot", type=float, default=None,
                    help="外部指定 Θ_tot(交換子ベース AlphaModel をスキップ; "
                         "大 N の前処理壁を回避)。未指定なら厳密計算。")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    out = generate_seeds(
        n=args.n,
        n_trot=args.ntrot,
        chi=args.chi,
        n_shots=args.shots,
        replicates=args.replicates,
        cutoff=args.cutoff,
        compress_every=args.compress_every,
        base_rng_seed=args.rng_seed,
        theta_tot=args.theta_tot,
        verbose=not args.quiet,
    )

    print(
        f"N={args.n} chi={args.chi} ntrot={args.ntrot}  "
        f"Theta_tot={out['theta_tot']:.6f}  "
        f"max_bond={out['mps_info']['max_bond']}  "
        f"max_drop={out['mps_info']['max_drop']:.2e}  "
        f"build={out['mps_info']['build_time_s']:.1f}s"
    )
    best = min(out["seeds"], key=lambda r: r["seed_energy"])
    estar = labs_optima.estar(args.n)
    print(
        f"best seed: E={best['seed_energy']}  MF={best['merit_factor']:.4f}  "
        f"(E*={estar})"
    )
    meds = [r["e_median"] for r in out["seeds"]]
    print(f"median(e_median)={int(np.median(meds))}  "
          f"#reach_opt={sum(1 for r in out['seeds'] if estar is not None and r['seed_energy'] == estar)}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.out}")
    return out


if __name__ == "__main__":
    main()
