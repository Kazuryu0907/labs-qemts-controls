"""Finite-time DCQO for LABS (Option A: stronger protocol).

Extends the impulse l=1 sampler (dcqo_sim.py) to a genuine finite-time schedule
that includes the adiabatic term H_ad(lambda), with the CORRECTED LABS Ising H_f
(exact, diag = E(s); the published Eq.2 two-body term is mis-specified, see
results/labs_hf_eq2_typo_20260615.md).

Per Trotter step at schedule point lambda (dlam = 1/n_steps, total time T):
    U_step = exp[-i T dlam (1-lambda) H_i] . exp[-i T dlam lambda H_f]
             . exp[alpha1(lambda) dlam O1]
- CD angle alpha1(lambda)*dlam is T-independent => sum over steps = Theta_tot.
- H_ad phase scales with T.  T->0  => impulse exp[Theta_tot O1] (recovers dcqo_sim).
                              T->inf => adiabatic following => H_f ground state
                                        = LABS optimum (corrected H_f).

H_i = sum_j hx X_j  (hx=-1): exp(-i a H_i) = prod_j exp(-i a hx X_j), single-qubit.
H_f diagonal: diag[s] = E(s) (corrected). exp(-i b H_f) = elementwise phase.
O1 CD term: reuse apply_O1_fused_step from dcqo_sim.
"""
from __future__ import annotations
import sys
import math
import numpy as np
from collections import defaultdict

import labs_core
from dcqo_sim import (build_Hi, commutator, PauliSum, _string_from_ops, _Z,
                      _trace_norm_over_dim, _inner_over_dim, _o1_groups,
                      apply_O1_fused_step, initial_plus_state, sample_seed,
                      _simpson, _get_xp)


# ---------------------------------------------------------------------------
# Corrected LABS Ising H_f (exact: diag = E(s))
# ---------------------------------------------------------------------------
def build_Hf_correct(n: int) -> PauliSum:
    """Exact LABS Ising from E(s)=sum_k C_k^2 expanded into Z-strings (drop const)."""
    terms = defaultdict(float)
    for k in range(1, n):
        P = [(i, i + k) for i in range(n - k)]
        for a in P:
            for b in P:
                cnt = defaultdict(int)
                for s in (a[0], a[1], b[0], b[1]):
                    cnt[s] ^= 1
                st = tuple(sorted(s for s in cnt if cnt[s]))
                if st:
                    terms[st] += 1.0
    H = PauliSum()
    for st, c in terms.items():
        am, bm = _string_from_ops({s: _Z for s in st})
        H.add(am, bm, c)
    return H.prune()


class AlphaCorrect:
    """alpha1(lambda) for the corrected H_f (same variational formula as dcqo_sim)."""
    def __init__(self, n: int):
        self.n = n
        Hi = build_Hi(n)
        Hf = build_Hf_correct(n)
        self.O1 = commutator(Hi, Hf, n).prune()
        self.Gamma1 = _trace_norm_over_dim(self.O1)
        Cii = commutator(Hi, self.O1, n)
        Cif = commutator(Hf, self.O1, n)
        self.T_ii = _trace_norm_over_dim(Cii)
        self.T_if = _inner_over_dim(Cii, Cif)
        self.T_ff = _trace_norm_over_dim(Cif)

    def gamma2(self, lam):
        a = 1.0 - lam
        return a * a * self.T_ii + 2.0 * lam * a * self.T_if + lam * lam * self.T_ff

    def alpha1(self, lam):
        g = self.gamma2(lam)
        return 0.0 if abs(g) < 1e-300 else -self.Gamma1 / g

    def theta_tot(self, nq=2001):
        xs = np.linspace(0.0, 1.0, nq)
        return float(_simpson(np.array([self.alpha1(float(x)) for x in xs]), xs))


# ---------------------------------------------------------------------------
# Diagonal of corrected H_f = E(s) for all 2^n basis states
# ---------------------------------------------------------------------------
def labs_energy_diag(n: int, xp=np):
    """diag[x] = E(s(x)) for x in [0,2^n), s_j = 1-2*bit_j.  Gray-code O(2^n) build."""
    dim = 1 << n
    diag = np.empty(dim, dtype=np.float64)
    # base state x=0 -> all spins +1
    s = np.ones(n, dtype=np.int64)
    # C_k for all k at current state
    C = np.array([int(sum(s[i] * s[i + k] for i in range(n - k))) for k in range(1, n)])
    diag[0] = float(np.sum(C * C))
    prev = 0
    for g in range(1, dim):
        gray = g ^ (g >> 1)
        flip = (gray ^ prev).bit_length() - 1  # bit position that changed
        prev = gray
        # flipping spin j: s_j -> -s_j ; update C_k for k touching j
        j = flip
        sj = s[j]
        for k in range(1, n):
            # pairs (i,i+k) with i==j or i+k==j
            d = 0
            if j + k < n:
                d += s[j] * s[j + k]
            if j - k >= 0:
                d += s[j - k] * s[j]
            # contribution of these pairs to C_k currently uses s_j; after flip sign flips
            C[k - 1] -= 2 * d  # since s_j flips, each term s_j*s_other negates: delta = -2*term
        s[j] = -sj
        diag[g] = float(np.sum(C * C))
    return xp.asarray(diag)


# ---------------------------------------------------------------------------
# Statevector ops
# ---------------------------------------------------------------------------
def apply_Hi_step(state, a, n, hx=-1.0, backend="numpy"):
    """exp(-i a H_i) = prod_j exp(-i a hx X_j).  exp(-i th X)=cos th I - i sin th X."""
    xp = _get_xp(backend)
    th = a * hx
    c = math.cos(th)
    s = math.sin(th)
    dim = 1 << n
    idx = xp.arange(dim, dtype=xp.int64)
    for j in range(n):
        bit = 1 << j
        m0 = (idx & bit) == 0
        i0 = idx[m0]
        i1 = i0 | bit
        a0 = state[i0]
        a1 = state[i1]
        # exp(-i th X) = [[c, -i s],[-i s, c]]
        state[i0] = c * a0 - 1j * s * a1
        state[i1] = -1j * s * a0 + c * a1
    return state


def apply_Hf_step(state, b, diag, backend="numpy"):
    """exp(-i b H_f), H_f diagonal with eigenvalues diag.  global const irrelevant."""
    xp = _get_xp(backend)
    phase = xp.exp((-1j * b) * diag.astype(xp.complex64))
    state *= phase
    return state


def schedule_lambda(s, kind="sin2"):
    """lambda(s), s in [0,1]; returns (lam, dlam_ds factor for lambda-dot)."""
    if kind == "linear":
        return s, 1.0
    # smooth sin^2 ramp: lam = sin^2(pi s /2), lam' = (pi/2) sin(pi s)
    lam = math.sin(0.5 * math.pi * s) ** 2
    dlam = 0.5 * math.pi * math.sin(math.pi * s)
    return lam, dlam


def run_dcqo_finite(n, T, n_steps=200, alpha=None, backend="numpy",
                    schedule="sin2", diag=None, with_cd=True, with_had=True):
    """Finite-time DCQO evolution. Returns statevector.

    T: total annealing time (T=0 -> impulse; large T -> adiabatic).
    """
    if alpha is None:
        alpha = AlphaCorrect(n)
    if diag is None and with_had:
        diag = labs_energy_diag(n, _get_xp(backend))
    groups = _o1_groups(alpha.O1, n)

    state = initial_plus_state(n, backend)
    ds = 1.0 / n_steps
    for step in range(n_steps):
        s_mid = (step + 0.5) * ds
        lam, dlamds = schedule_lambda(s_mid, schedule)
        dlam = dlamds * ds  # actual dlambda over this step
        dt = T * ds         # physical time slice
        # CD term: exp[alpha1(lam)*dlam * O1]  (T-independent)
        if with_cd:
            theta_cd = alpha.alpha1(lam) * dlam
            state = apply_O1_fused_step(state, groups, theta_cd, n, backend)
        # H_ad term: exp[-i dt (1-lam) H_i] exp[-i dt lam H_f]
        if with_had and T > 0:
            state = apply_Hi_step(state, dt * (1.0 - lam), n, backend=backend)
            state = apply_Hf_step(state, dt * lam, diag, backend=backend)
    # renormalize (Trotter is unitary but float drift)
    xp = _get_xp(backend)
    state /= xp.sqrt(xp.sum(xp.abs(state) ** 2))
    return state


def generate_finite_seeds(n, T, n_steps=200, replicates=30, n_shots=50000,
                          base_rng_seed=0, backend="numpy", alpha=None, diag=None,
                          schedule="sin2"):
    state = run_dcqo_finite(n, T, n_steps, alpha=alpha, backend=backend,
                            schedule=schedule, diag=diag)
    out = []
    for r in range(replicates):
        res = sample_seed(state, n, n_shots, base_rng_seed + r, backend)
        res["replicate"] = r
        out.append(res)
    return out


# ---------------------------------------------------------------------------
# Small-N validation / T-sweep
# ---------------------------------------------------------------------------
def _validate(n=14, n_steps=200, reps=20, shots=20000):
    import time
    alpha = AlphaCorrect(n)
    th = alpha.theta_tot()
    diag = labs_energy_diag(n)
    # sanity: diag minimum == LABS optimum?
    bf_opt = min(labs_core.energy([1 - 2 * ((x >> i) & 1) for i in range(n)])
                 for x in range(1 << n))
    print(f"n={n}: diag.min={diag.min():.0f} LABS_opt={bf_opt} match={int(diag.min())==bf_opt} "
          f"Theta_tot={th:.4e}", flush=True)
    for T in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
        t0 = time.time()
        seeds = generate_finite_seeds(n, T, n_steps, reps, shots, 0, "numpy", alpha, diag)
        se = np.array([s["seed_energy"] for s in seeds])
        print(f"   T={T:5.1f}: best={int(se.min())} med={np.median(se):.0f} "
              f"MF={n*n/(2*np.median(se)):.2f}  ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [14]
    for n in ns:
        _validate(n)
    print("END", flush=True)
