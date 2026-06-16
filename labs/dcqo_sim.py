"""DCQO seed generator for LABS (arXiv:2511.04553) — statevector simulator.

正本仕様: results/labs_dcqo_spec_20260612.md

このモジュールは以下を提供する:
  (a) α_1(λ) を Pauli 文字列代数で厳密計算(任意 N、密行列不要)
      - O_1 = [H_ad, ∂_λ H_ad] を Pauli 項リストとして展開
      - Γ_1 = Tr[O_1† O_1]/2^N = Σ c_j^2(直交性)
      - O_2 = [H_ad, O_1] = (1-λ)[H_i,O_1] + λ[H_f,O_1]、交換子は Pauli 代数で展開
      - Γ_2(λ)/2^N = (1-λ)^2 T_ii + 2λ(1-λ) T_if + λ^2 T_ff
      - α_1(λ) = -Γ_1/Γ_2、Θ_tot = ∫_0^1 α_1(λ) dλ
  (b) statevector エンジン(numpy CPU / CuPy GPU、同一コードパス)
      - |+>^⊗N から exp[Θ_tot O_1] を Eq.B2 の Trotter 積で適用
      - O_1 の各 Y 位置をサイト融合して 1 パス回転(厳密)
  (c) サンプリング → s_i=1-2b_i → E(s) (labs_core) → argmin E シード

CLI:
  python labs/dcqo_sim.py --n 16 --ntrot 64 --shots 100000 \
      --replicates 5 --backend numpy --out out.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

import labs_core


# ---------------------------------------------------------------------------
# Pauli 文字列代数
#
# 1 つの Pauli 文字列を {site: op} の dict で表現するのは遅いので、
# 純粋にビット代数で扱う。各サイトの 1-qubit Pauli を 2 ビット符号化:
#   I = 0 (00), X = 1 (01), Z = 2 (10), Y = 3 (11)
# 文字列は (a_mask, b_mask) の整数ペアで表す:
#   site i の下位ビット = (a_mask >> i) & 1, 上位ビット = (b_mask >> i) & 1
#   op_i = low + 2*high  (low=a bit, high=b bit)
# つまり a_mask = X|Y のサイト集合、b_mask = Z|Y のサイト集合。
#
# 積 σ_a σ_b はサイトごとに σ_aσ_b = δ I + i ε σ_c。Pauli 文字列積の
# 文字列部分は (a_mask) XOR, (b_mask) XOR で得られ、位相は ±1,±i。
# ---------------------------------------------------------------------------

# 1-qubit Pauli code 同士の積: result_code, phase (phase ∈ {1, 1j, -1, -1j})
# code: 0=I,1=X,2=Z,3=Y
_PAULI_MUL: Dict[Tuple[int, int], Tuple[int, complex]] = {}


def _build_pauli_mul() -> None:
    # 物理 Pauli 行列で総当たり計算
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    mats = {0: I, 1: X, 2: Z, 3: Y}
    for a, Ma in mats.items():
        for b, Mb in mats.items():
            prod = Ma @ Mb
            # prod = phase * mats[c] のはず
            for c, Mc in mats.items():
                # find scalar
                # pick first nonzero entry of Mc
                idx = np.argwhere(np.abs(Mc) > 1e-9)[0]
                r, col = idx
                if abs(Mc[r, col]) > 1e-9:
                    phase = prod[r, col] / Mc[r, col]
                    if np.allclose(prod, phase * Mc, atol=1e-9):
                        _PAULI_MUL[(a, b)] = (c, complex(phase))
                        break


_build_pauli_mul()


class PauliSum:
    """Pauli 文字列 -> 係数(複素)の dict。

    文字列キーは (a_mask, b_mask) の整数ペア。
    a_mask: X or Y を持つサイトのビットマスク
    b_mask: Z or Y を持つサイトのビットマスク
    op_i = (a bit) + 2*(b bit) with code 0=I,1=X,2=Z,3=Y
    """

    __slots__ = ("terms",)

    def __init__(self) -> None:
        self.terms: Dict[Tuple[int, int], complex] = defaultdict(complex)

    def add(self, a_mask: int, b_mask: int, coef: complex) -> None:
        self.terms[(a_mask, b_mask)] += coef

    def prune(self, tol: float = 1e-12) -> "PauliSum":
        for key in [k for k, v in self.terms.items() if abs(v) < tol]:
            del self.terms[key]
        return self


def _site_codes(a_mask: int, b_mask: int, n: int) -> List[int]:
    return [((a_mask >> i) & 1) + 2 * ((b_mask >> i) & 1) for i in range(n)]


def _mul_strings(
    a1: int, b1: int, a2: int, b2: int, n: int
) -> Tuple[int, int, complex]:
    """2 つの Pauli 文字列の積。result (a_mask, b_mask, phase)。"""
    ra, rb = 0, 0
    phase: complex = 1.0 + 0j
    # サイトごとに非自明なところだけ処理(両方 I のサイトはスキップ)
    active = (a1 | b1 | a2 | b2)
    i = 0
    while active:
        if active & 1:
            c1 = ((a1 >> i) & 1) + 2 * ((b1 >> i) & 1)
            c2 = ((a2 >> i) & 1) + 2 * ((b2 >> i) & 1)
            c, ph = _PAULI_MUL[(c1, c2)]
            phase *= ph
            ra |= (c & 1) << i
            rb |= ((c >> 1) & 1) << i
        active >>= 1
        i += 1
    return ra, rb, phase


def commutator(left: PauliSum, right: PauliSum, n: int) -> PauliSum:
    """[left, right] = left*right - right*left as PauliSum."""
    out = PauliSum()
    lt = list(left.terms.items())
    rt = list(right.terms.items())
    for (a1, b1), c1 in lt:
        if abs(c1) < 1e-14:
            continue
        for (a2, b2), c2 in rt:
            if abs(c2) < 1e-14:
                continue
            ra, rb, ph1 = _mul_strings(a1, b1, a2, b2, n)
            rb2, rb2b, ph2 = _mul_strings(a2, b2, a1, b1, n)
            # left*right
            out.terms[(ra, rb)] += c1 * c2 * ph1
            # right*left は同じ文字列 (XOR は可換) なので (ra, rb) と同じキー
            out.terms[(ra, rb)] -= c1 * c2 * ph2
    return out.prune()


# ---------------------------------------------------------------------------
# Hamiltonian / O_1 構成 (Pauli 文字列, 1-origin -> 0-origin)
# ---------------------------------------------------------------------------


def _two_body_terms(n: int) -> List[Tuple[int, int]]:
    """H_f の 2 体項のサイト集合 (i, i+k) を 0-origin で返す。"""
    out = []
    for i in range(1, n - 2 + 1):
        for k in range(1, (n - i) // 2 + 1):
            out.append((i - 1, i + k - 1))
    return out


def _four_body_terms(n: int) -> List[Tuple[int, int, int, int]]:
    """H_f の 4 体項 (i, i+t, i+k, i+k+t) を 0-origin で返す。"""
    out = []
    for i in range(1, n - 3 + 1):
        for t in range(1, (n - i - 1) // 2 + 1):
            for k in range(t + 1, (n - i - t) + 1):
                out.append((i - 1, i + t - 1, i + k - 1, i + k + t - 1))
    return out


# code helpers
_X, _Z, _Y = 1, 2, 3


def _string_from_ops(ops: Dict[int, int]) -> Tuple[int, int]:
    a, b = 0, 0
    for i, c in ops.items():
        a |= (c & 1) << i
        b |= ((c >> 1) & 1) << i
    return a, b


def build_Hf(n: int) -> PauliSum:
    """H_f = 2 Σ ZZ + 4 Σ ZZZZ (Eq.2)."""
    H = PauliSum()
    for (a, b) in _two_body_terms(n):
        am, bm = _string_from_ops({a: _Z, b: _Z})
        H.add(am, bm, 2.0)
    for (a, b, c, d) in _four_body_terms(n):
        am, bm = _string_from_ops({a: _Z, b: _Z, c: _Z, d: _Z})
        H.add(am, bm, 4.0)
    return H.prune()


def build_Hi(n: int, hx: float = -1.0) -> PauliSum:
    """H_i = Σ_j hx σ_x^j."""
    H = PauliSum()
    for j in range(n):
        am, bm = _string_from_ops({j: _X})
        H.add(am, bm, hx)
    return H.prune()


def build_O1(n: int, hx: float = -1.0) -> PauliSum:
    """O_1 = [H_ad, ∂_λ H_ad] (Eq.B1).

    導出: O_1 = [(1-λ)H_i + λ H_f, H_f - H_i] = [H_i, H_f] (λ 消える)。
    Eq.B1 は -i O_1 = 4 Σ h_i^x Y_i Z... + ... の形。h^x=-1 を代入し
    O_1 = i Σ (係数) (Y 1 文字 + Z 複数) として組む。

    符号規約: Eq.B1 の係数を h^x=-1 で評価したものと、直接交換子
    [H_i, H_f] が一致するよう係数 = -1j * 4 * h^x (= +4j when hx=-1) とする
    (test_o1_matches_commutator が密行列 [H_i,H_f] と突合せて保証)。

    各 Z 文字列で 1 文字を Y に置換した項の総和。
    係数: 2 体由来 4, 4 体由来 8。h^x 因子が掛かる。
    """
    O1 = PauliSum()
    # 2 体ブロック: site a, b。Y_a Z_b と Z_a Y_b
    for (a, b) in _two_body_terms(n):
        am, bm = _string_from_ops({a: _Y, b: _Z})
        O1.add(am, bm, -1j * 4.0 * hx)
        am, bm = _string_from_ops({a: _Z, b: _Y})
        O1.add(am, bm, -1j * 4.0 * hx)
    # 4 体ブロック: site p0,p1,p2,p3。各文字を順に Y に。係数 8 h_*^x
    for (p0, p1, p2, p3) in _four_body_terms(n):
        for yi in (p0, p1, p2, p3):
            ops = {}
            for p in (p0, p1, p2, p3):
                ops[p] = _Y if p == yi else _Z
            am, bm = _string_from_ops(ops)
            O1.add(am, bm, -1j * 8.0 * hx)
    return O1.prune()


# ---------------------------------------------------------------------------
# α_1(λ) と Θ_tot
# ---------------------------------------------------------------------------


def _trace_norm_over_dim(p: PauliSum) -> float:
    """Tr[P† P] / 2^N = Σ_j |c_j|^2 (直交性)。"""
    return float(sum((c.conjugate() * c).real for c in p.terms.values()))


def _inner_over_dim(p: PauliSum, q: PauliSum) -> float:
    """Tr[P† Q] / 2^N = Σ_s conj(c_p(s)) c_q(s)。実部を返す。"""
    acc = 0.0
    for key, cp in p.terms.items():
        cq = q.terms.get(key)
        if cq is not None:
            acc += (cp.conjugate() * cq).real
    return acc


class AlphaModel:
    """α_1(λ) = -Γ_1 / Γ_2(λ) を Pauli 代数で構築。

    Γ_1 = Tr[O_1† O_1]/2^N (λ 非依存)
    O_2 = [H_ad, O_1] = (1-λ) C_ii + λ C_if,  C_ii=[H_i,O_1], C_if=[H_f,O_1]
    Γ_2(λ)/2^N = (1-λ)^2 T_ii + 2λ(1-λ) T_if + λ^2 T_ff
       T_ii = <C_ii, C_ii>, T_if = <C_ii, C_if>, T_ff = <C_if, C_if>
    """

    def __init__(self, n: int, hx: float = -1.0):
        self.n = n
        self.O1 = build_O1(n, hx)
        self.Gamma1 = _trace_norm_over_dim(self.O1)
        Hi = build_Hi(n, hx)
        Hf = build_Hf(n)
        C_ii = commutator(Hi, self.O1, n)
        C_if = commutator(Hf, self.O1, n)
        self.T_ii = _trace_norm_over_dim(C_ii)
        self.T_if = _inner_over_dim(C_ii, C_if)
        self.T_ff = _trace_norm_over_dim(C_if)

    def gamma2(self, lam: float) -> float:
        a = 1.0 - lam
        return a * a * self.T_ii + 2.0 * lam * a * self.T_if + lam * lam * self.T_ff

    def alpha1(self, lam: float) -> float:
        g2 = self.gamma2(lam)
        if abs(g2) < 1e-300:
            return 0.0
        return -self.Gamma1 / g2

    def theta_tot(self, n_quad: int = 2001) -> float:
        """Θ_tot = ∫_0^1 α_1(λ) dλ (高密度 Simpson)。"""
        if n_quad % 2 == 0:
            n_quad += 1
        xs = np.linspace(0.0, 1.0, n_quad)
        ys = np.array([self.alpha1(float(x)) for x in xs])
        return float(_simpson(ys, xs))


def _simpson(y: np.ndarray, x: np.ndarray) -> float:
    h = x[1] - x[0]
    n = len(y) - 1
    s = y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-1:2].sum()
    return s * h / 3.0


# ---------------------------------------------------------------------------
# statevector エンジン (numpy / cupy 同一コードパス)
#
# O_1 = i Σ_j r_j P_j で P_j は (Y at one site i) ⊗ (Z 複数)。
# exp[Θ O_1] = exp[i Θ Σ r_j P_j]。各 P_j はエルミートで固有値 ±1。
# サイト融合: 同じ Y 位置 i の項はすべて互いに可換 (Y_i Z_A·Y_i Z_B = Z_{A△B}
# は対称)。よって site i のグループは exp[i Σ_j Θ r_j (Z部分) Y_i] と書ける。
# 振幅対 (x with bit_i=0, x⊕e_i) ごとに角度
#   φ(x) = Σ_j Θ r_j (-1)^{<z_mask_j, x>}
# の Y 回転を 1 パスで適用する。
#
#   exp[i φ Y_i] は 2x2 で [[cosφ, sinφ],[-sinφ, cosφ]] を (|0_i>, |1_i>) 対に。
#   (Y = [[0,-i],[i,0]], exp[iφY] = cos φ I + i sin φ Y
#        = [[cosφ, sinφ],[-sinφ, cosφ]])
# ---------------------------------------------------------------------------


def _get_xp(backend: str):
    if backend in ("cupy", "cupy_slow"):
        import cupy as cp  # type: ignore

        return cp
    return np


# ---------------------------------------------------------------------------
# CuPy RawKernel: site 融合 Y 回転を 1 カーネルで(メモリ帯域最適)
#
# pair index p ∈ [0, 2^{N-1}) を grid-stride loop で回す:
#   x0 = (p の bit yi に 0 を挿入した index), x1 = x0 | (1<<yi)
#   φ = Σ_j angle_j * sign_j(x0),  sign_j = parity(z_mask_j & x0) ? -1 : +1
#   exp[iφ Y] = [[cosφ, sinφ],[-sinφ, cosφ]] を (ψ[x0], ψ[x1]) 対に in-place 適用
# angle_j = theta * r_j をホスト側で畳んで渡す(カーネル内は積和のみ)。
# ---------------------------------------------------------------------------

_DCQO_KERNEL_SRC = r"""
#include <cuComplex.h>
extern "C" __global__
void apply_fused_y(
        cuFloatComplex* __restrict__ psi,
        const unsigned long long* __restrict__ z_masks,
        const float* __restrict__ angles,
        const int n_terms,
        const int yi,
        const unsigned long long n_pairs)
{
    const unsigned long long bit = 1ULL << yi;
    const unsigned long long low_mask = bit - 1ULL;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long p = (unsigned long long)blockIdx.x * blockDim.x
                                 + threadIdx.x;
         p < n_pairs; p += stride) {
        // p の bit yi に 0 を挿入 -> x0
        unsigned long long x0 = (p & low_mask) | ((p & ~low_mask) << 1);
        unsigned long long x1 = x0 | bit;
        float phi = 0.0f;
        for (int j = 0; j < n_terms; ++j) {
            unsigned long long v = z_masks[j] & x0;
            // parity: __popcll が 1 命令で立ちビット数を返す
            int par = __popcll(v) & 1;
            float sign = par ? -1.0f : 1.0f;
            phi += angles[j] * sign;
        }
        float c = cosf(phi);
        float s = sinf(phi);
        cuFloatComplex a0 = psi[x0];
        cuFloatComplex a1 = psi[x1];
        // [[c, s], [-s, c]]
        psi[x0] = make_cuFloatComplex(c * cuCrealf(a0) + s * cuCrealf(a1),
                                      c * cuCimagf(a0) + s * cuCimagf(a1));
        psi[x1] = make_cuFloatComplex(-s * cuCrealf(a0) + c * cuCrealf(a1),
                                      -s * cuCimagf(a0) + c * cuCimagf(a1));
    }
}
"""

_DCQO_KERNEL_CACHE = {}


def _get_dcqo_kernel():
    import cupy as cp  # type: ignore

    dev = cp.cuda.runtime.getDevice()
    k = _DCQO_KERNEL_CACHE.get(dev)
    if k is None:
        mod = cp.RawModule(code=_DCQO_KERNEL_SRC, options=("--use_fast_math",))
        k = mod.get_function("apply_fused_y")
        _DCQO_KERNEL_CACHE[dev] = k
    return k


def _groups_to_device(groups, n, theta: float):
    """各 site の (z_masks: uint64[], angles: float32[]) デバイス配列を構築。

    angle_j = theta * r_j をホスト側で畳んで渡す。site あたり高々数百項。
    """
    import cupy as cp  # type: ignore

    dev_groups = {}
    for yi in range(n):
        grp = groups.get(yi)
        if not grp:
            continue
        z = np.empty(len(grp), dtype=np.uint64)
        ang = np.empty(len(grp), dtype=np.float32)
        for j, (z_mask, r_j) in enumerate(grp):
            z[j] = z_mask
            ang[j] = theta * r_j
        dev_groups[yi] = (cp.asarray(z), cp.asarray(ang))
    return dev_groups


def apply_O1_fused_step_raw(state, dev_groups, n: int):
    """RawKernel 版 1 Trotter ステップ。site i=0..N-1 の順に in-place 適用。

    state: cupy complex64 配列(in-place 更新)。dev_groups は
    _groups_to_device で前計算済み(angle に theta が畳まれている)。
    """
    import cupy as cp  # type: ignore

    kernel = _get_dcqo_kernel()
    n_pairs = 1 << (n - 1)
    threads = 256
    blocks = min(65535, (n_pairs + threads - 1) // threads)
    for yi in range(n):
        dg = dev_groups.get(yi)
        if dg is None:
            continue
        z_dev, ang_dev = dg
        kernel(
            (blocks,),
            (threads,),
            (
                state,
                z_dev,
                ang_dev,
                np.int32(z_dev.shape[0]),
                np.int32(yi),
                np.uint64(n_pairs),
            ),
        )
    return state


def _o1_groups(O1: PauliSum, n: int):
    """O_1 = i Σ r_j P_j を Y 位置でグループ化。

    返り値: dict[y_site] = list of (z_mask, r_j)
      r_j は実係数(O_1 の係数 c_j = i*r_j なので r_j = Im(c_j))。
    """
    groups: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for (a_mask, b_mask), coef in O1.terms.items():
        codes = _site_codes(a_mask, b_mask, n)
        ysites = [i for i, c in enumerate(codes) if c == _Y]
        assert len(ysites) == 1, "O_1 の各項は Y を 1 つだけ持つ"
        yi = ysites[0]
        z_mask = 0
        for i, c in enumerate(codes):
            if c == _Z:
                z_mask |= 1 << i
        r_j = coef.imag  # coef = i * r_j
        groups[yi].append((z_mask, r_j))
    return groups


def _parity(mask: int, idx_array, xp):
    """各基底状態(行 = idx_array のビット表現)に対する <mask, x> パリティ。

    idx_array: shape (2^N,) の状態インデックス配列。
    返り: (-1)^{popcount(mask & x)} の配列。
    """
    v = idx_array & mask
    # popcount parity
    # XOR-fold
    p = v.copy()
    shift = 1
    bits = mask.bit_length()
    while shift <= bits:
        p ^= (p >> shift)
        shift <<= 1
    return 1.0 - 2.0 * (p & 1).astype(xp.float32)


def initial_plus_state(n: int, backend: str = "numpy"):
    xp = _get_xp(backend)
    dim = 1 << n
    amp = 1.0 / math.sqrt(dim)
    return xp.full(dim, amp, dtype=xp.complex64)


def apply_O1_fused_step(state, groups, theta: float, n: int, backend: str = "numpy"):
    """Eq.B2 1 Trotter ステップ: site i=0..N-1 の順に全グループを適用(融合)。"""
    xp = _get_xp(backend)
    dim = 1 << n
    idx = xp.arange(dim, dtype=xp.int64)
    for yi in range(n):
        grp = groups.get(yi)
        if not grp:
            continue
        bit = 1 << yi
        mask0 = (idx & bit) == 0
        idx0 = idx[mask0]  # bit_i = 0
        idx1 = idx0 | bit  # bit_i = 1 (partner)
        # φ(x) = Σ_j theta * r_j * (-1)^{<z_mask_j, x>}, x = idx0
        phi = xp.zeros(idx0.shape[0], dtype=xp.float32)
        for z_mask, r_j in grp:
            phi = phi + (theta * r_j) * _parity(z_mask, idx0, xp)
        c = xp.cos(phi).astype(xp.complex64)
        s = xp.sin(phi).astype(xp.complex64)
        a0 = state[idx0]
        a1 = state[idx1]
        # exp[iφ Y] = [[cosφ, sinφ],[-sinφ, cosφ]]
        state[idx0] = c * a0 + s * a1
        state[idx1] = -s * a0 + c * a1
    return state


def run_dcqo_state(
    n: int,
    n_trot: int = 64,
    backend: str = "numpy",
    alpha: AlphaModel = None,
    theta_tot: float = None,
):
    """|+>^⊗N に Eq.B2 Trotter 積(n_trot ステップ, 各角 Θ_tot/n_trot)を適用。

    返り値: (state, theta_tot, alpha_model)
    """
    if alpha is None:
        alpha = AlphaModel(n)
    if theta_tot is None:
        theta_tot = alpha.theta_tot()
    groups = _o1_groups(alpha.O1, n)
    theta_step = theta_tot / n_trot

    if backend == "cupy":
        # RawKernel 高速経路: state は complex64 のまま、angle に
        # theta_step を畳んだデバイス配列を 1 度だけ構築して全 step 再利用。
        state = initial_plus_state(n, "cupy")
        dev_groups = _groups_to_device(groups, n, theta_step)
        for _ in range(n_trot):
            state = apply_O1_fused_step_raw(state, dev_groups, n)
        return state, theta_tot, alpha

    # numpy / cupy_slow: 旧 per-term Python ループ経路(検証用)。
    state = initial_plus_state(n, backend)
    for _ in range(n_trot):
        state = apply_O1_fused_step(state, groups, theta_step, n, backend)
    return state, theta_tot, alpha


# ---------------------------------------------------------------------------
# ナイーブ項順適用(検証用, 小 N 専用)
# ---------------------------------------------------------------------------


def _pauli_string_matrix(a_mask: int, b_mask: int, n: int) -> np.ndarray:
    """Pauli 文字列を密行列で構成(小 N 専用)。"""
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    mats = {0: I, _X: X, _Z: Z, _Y: Y}
    codes = _site_codes(a_mask, b_mask, n)
    # qubit 0 は最下位ビット。kron 順は (site n-1) ⊗ ... ⊗ (site 0)
    M = np.array([[1.0 + 0j]])
    for i in range(n - 1, -1, -1):
        M = np.kron(M, mats[codes[i]])
    return M


def pauli_sum_matrix(p: PauliSum, n: int) -> np.ndarray:
    dim = 1 << n
    M = np.zeros((dim, dim), dtype=complex)
    for (a, b), c in p.terms.items():
        M += c * _pauli_string_matrix(a, b, n)
    return M


def apply_O1_naive_step(state: np.ndarray, O1: PauliSum, theta: float, n: int):
    """Eq.B2 の項順で各 exp[i theta r_j P_j] を順次適用(密行列, 小 N)。"""
    for (a, b), coef in O1.terms.items():
        r_j = coef.imag  # coef = i r_j, exp[i theta r_j P]
        P = _pauli_string_matrix(a, b, n)
        # exp[i theta r_j P], P^2 = I  => cos(theta r_j) I + i sin(theta r_j) P
        ang = theta * r_j
        U = math.cos(ang) * np.eye(1 << n) + 1j * math.sin(ang) * P
        state = U @ state
    return state


# ---------------------------------------------------------------------------
# サンプリング & シード
# ---------------------------------------------------------------------------


def _to_numpy(state, backend: str):
    if backend in ("cupy", "cupy_slow"):
        import cupy as cp  # type: ignore

        return cp.asnumpy(state)
    return state


def sample_seed(
    state,
    n: int,
    n_shots: int = 100_000,
    rng_seed: int = 0,
    backend: str = "numpy",
):
    """|ψ|^2 から n_shots 多項分布サンプリング → argmin E シード。

    返り値 dict: seed_bits, seed_energy, merit_factor, e_min, e_median, e_p10
    """
    sv = _to_numpy(state, backend)
    probs = np.abs(sv.astype(np.complex128)) ** 2
    probs = probs / probs.sum()
    rng = np.random.default_rng(rng_seed)
    dim = 1 << n
    counts = rng.multinomial(n_shots, probs)
    sampled = np.nonzero(counts)[0]

    best_e = None
    best_x = None
    energies = []
    weights = []
    for x in sampled:
        bits = [(int(x) >> i) & 1 for i in range(n)]
        s = [1 - 2 * b for b in bits]
        e = labs_core.energy(s)
        energies.append(e)
        weights.append(int(counts[x]))
        if best_e is None or e < best_e:
            best_e = e
            best_x = x

    bits = [(int(best_x) >> i) & 1 for i in range(n)]
    s = [1 - 2 * b for b in bits]
    mf = labs_core.merit_factor(s)

    # shot 加重のエネルギー分布要約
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
        "n_distinct_sampled": int(len(sampled)),
    }


def generate_seeds(
    n: int,
    n_trot: int = 64,
    n_shots: int = 100_000,
    replicates: int = 5,
    backend: str = "numpy",
    base_rng_seed: int = 0,
):
    """状態は 1 度だけ作り、shot だけ変えて replicates 個のシードを出す。"""
    state, theta_tot, alpha = run_dcqo_state(n, n_trot, backend)
    results = []
    for r in range(replicates):
        res = sample_seed(state, n, n_shots, base_rng_seed + r, backend)
        res["replicate"] = r
        results.append(res)
    return {
        "n": n,
        "n_trot": n_trot,
        "n_shots": n_shots,
        "backend": backend,
        "theta_tot": float(theta_tot),
        "alpha1_half": float(alpha.alpha1(0.5)),
        "Gamma1": float(alpha.Gamma1),
        "seeds": results,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description="DCQO LABS seed generator")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--ntrot", type=int, default=64)
    ap.add_argument("--shots", type=int, default=100_000)
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument(
        "--backend",
        choices=["numpy", "cupy", "cupy_slow"],
        default="numpy",
        help="cupy=RawKernel 高速経路, cupy_slow=旧 per-term ループ(検証用)",
    )
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)

    out = generate_seeds(
        n=args.n,
        n_trot=args.ntrot,
        n_shots=args.shots,
        replicates=args.replicates,
        backend=args.backend,
        base_rng_seed=args.rng_seed,
    )

    print(f"N={args.n}  Theta_tot={out['theta_tot']:.6f}  "
          f"alpha1(0.5)={out['alpha1_half']:.6f}")
    best = min(out["seeds"], key=lambda r: r["seed_energy"])
    print(f"best seed: E={best['seed_energy']}  MF={best['merit_factor']:.4f}  "
          f"bits={best['seed_bits']}")
    print(f"shot dist: e_min={best['e_min']} median={best['e_median']} "
          f"p10={best['e_p10']}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.out}")
    return out


if __name__ == "__main__":
    main()
