"""l=2 nested-commutator CD vs l=1, DENSE small-N validation gate (Option A).

Variational AGP with ansatz A_lambda = sum_k alpha_k O^(2k-1), nested commutators
O^(1)=[H,dH], O^(2)=[H,O^(1)], O^(3)=[H,O^(2)], O^(4)=[H,O^(3)], with H=Had(lambda).
Residual G = dH - i[A,H] = dH + sum_k alpha_k B_k, B_k = i[Had,O^(2k-1)] = i O^(2k).
Least action: minimize ||G||^2 -> M alpha = v, M_kl=Re<B_k,B_l>, v_k=-Re<B_k,dH>.
  (<X,Y> = Tr(X^dag Y)/2^N)

Impulse evolution (drop Had, integrate CD over lambda, path-ordered Trotter):
  |psi> = prod_lambda expm( dlam (alpha_1 O^(1) + alpha_2 O^(3)(lambda)) ) |+>
Generators O^(odd) are anti-Hermitian -> unitary.

Metrics vs l=1 (alpha_2=0): <E>=<psi|Hf|psi>, ground-state overlap, best-of-shots seed.
Corrected LABS H_f (diag=E(s)).
"""
import sys
import numpy as np
from scipy.linalg import expm
import labs_core

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def kron_op(n, sites_ops):
    """Build dense operator: dict {site: 2x2 mat}. qubit 0 = LSB."""
    mats = [I2] * n
    for s, m in sites_ops.items():
        mats[s] = m
    M = np.array([[1.0 + 0j]])
    for i in range(n - 1, -1, -1):
        M = np.kron(M, mats[i])
    return M


def build_Hi_dense(n, hx=-1.0):
    H = np.zeros((1 << n, 1 << n), dtype=complex)
    for j in range(n):
        H += hx * kron_op(n, {j: X})
    return H


def labs_diag(n):
    return np.array([labs_core.energy([1 - 2 * ((x >> i) & 1) for i in range(n)])
                     for x in range(1 << n)], dtype=float)


def build_Hf_dense(n):
    """Corrected LABS Ising = diag(E(s))."""
    return np.diag(labs_diag(n).astype(complex))


def comm(A, B):
    return A @ B - B @ A


def inner(A, B, dim):
    return np.trace(A.conj().T @ B) / dim


def alphas_l2(Hi, Hf, dim, lam):
    """Return (alpha1, alpha2) and operators O1, O3 at schedule point lam."""
    Had = (1 - lam) * Hi + lam * Hf
    dH = Hf - Hi
    O1 = comm(Had, dH)                 # = [Hi,Hf]
    O2 = comm(Had, O1)
    O3 = comm(Had, O2)
    O4 = comm(Had, O3)
    # Hermitian gauge potential A = sum_k alpha_k (i O^(2k-1)); residual
    # G = dH + sum_k alpha_k O^(2k) (Hermitian). Minimize ||G||^2:
    #   M_kl = <O^(2k),O^(2l)>, v_k = -<O^(2k),dH>.  (real for Hermitian ops)
    # Evolution generator = sum_k alpha_k O^(2k-1) (anti-Herm). ell=1 reduces to
    # alpha1=-Gamma1/gamma2 (verified).
    M = np.array([[inner(O2, O2, dim).real, inner(O2, O4, dim).real],
                  [inner(O4, O2, dim).real, inner(O4, O4, dim).real]])
    v = np.array([-inner(O2, dH, dim).real, -inner(O4, dH, dim).real])
    a = np.linalg.solve(M, v)
    a1_l1 = -inner(O2, dH, dim).real / inner(O2, O2, dim).real
    return a, a1_l1, O1, O3


def evolve_impulse(n, Hi, Hf, dim, n_slices, ell):
    """Path-ordered impulse CD evolution. ell in {1,2}."""
    psi = np.full(dim, 1.0 / np.sqrt(dim), dtype=complex)
    dl = 1.0 / n_slices
    for s in range(n_slices):
        lam = (s + 0.5) * dl
        (a1, a2), a1_l1, O1, O3 = alphas_l2(Hi, Hf, dim, lam)
        if ell == 1:
            gen = a1_l1 * O1
        else:
            gen = a1 * O1 + a2 * O3
        psi = expm(dl * gen) @ psi
    psi /= np.linalg.norm(psi)
    return psi


def seed_best(psi, diag, n, shots, rng_seed):
    p = np.abs(psi) ** 2
    p /= p.sum()
    rng = np.random.default_rng(rng_seed)
    counts = rng.multinomial(shots, p)
    samp = np.nonzero(counts)[0]
    return int(diag[samp].min())


def run(n, n_slices=120, reps=15, shots=20000):
    dim = 1 << n
    Hi = build_Hi_dense(n)
    Hf = build_Hf_dense(n)
    diag = np.real(np.diag(Hf))
    gs = diag.min()
    gs_mask = np.isclose(diag, gs)
    # check alpha1 of l=2 reduces to l=1 ref at lam=0.5
    (a1, a2), a1_l1, _, _ = alphas_l2(Hi, Hf, dim, 0.5)
    print(f"n={n} gs(E*)={gs:.0f}  alpha@0.5: l2=({a1:.4e},{a2:.4e}) l1ref={a1_l1:.4e}", flush=True)
    out = {}
    for ell in (1, 2):
        psi = evolve_impulse(n, Hi, Hf, dim, n_slices, ell)
        Emean = float(np.real(psi.conj() @ (diag * psi)))
        gso = float(np.sum(np.abs(psi[gs_mask]) ** 2))
        seeds = [seed_best(psi, diag, n, shots, r) for r in range(reps)]
        out[ell] = (Emean, gso, int(np.median(seeds)), int(min(seeds)))
        print(f"   l={ell}: <E>={Emean:.3f}  GSoverlap={gso:.3e}  "
              f"seed_med={out[ell][2]} seed_best={out[ell][3]}", flush=True)
    dE = out[2][0] - out[1][0]
    print(f"   => l2-l1: d<E>={dE:+.3f} (neg=better)  GS ratio={out[2][1]/max(out[1][1],1e-30):.2f}x",
          flush=True)
    return out


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [10, 12]
    for n in ns:
        run(n)
    print("END", flush=True)
