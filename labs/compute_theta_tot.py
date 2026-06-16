"""Compute exact Θ_tot for one N and append to a shared JSON.

AlphaModel(N) builds the C_ii/C_if commutators (the O(N^高次) wall for large N);
this is a one-time scalar computation per N, run on CPU (Mac) so the GPU box is
free for the MPS builds. Each N is independent → launch several in parallel.

usage: python compute_theta_tot.py --n 41 --out theta_tot_large.json
"""
from __future__ import annotations
import argparse
import json
import os
import time

import dcqo_sim as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", type=str, default="theta_tot_large.json")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[theta N={args.n}] building AlphaModel (commutators) ...", flush=True)
    a = D.AlphaModel(args.n)
    print(f"[theta N={args.n}] AlphaModel done ({time.time()-t0:.0f}s), integrating ...",
          flush=True)
    th = a.theta_tot()
    el = time.time() - t0
    rec = {
        "n": args.n,
        "theta_tot": float(th),
        "Gamma1": float(a.Gamma1),
        "T_ii": float(a.T_ii),
        "T_if": float(a.T_if),
        "T_ff": float(a.T_ff),
        "compute_s": float(el),
    }
    print(f"[theta N={args.n}] theta_tot={th:.10e}  ({el:.0f}s)", flush=True)

    # マージ書き込み(他 N と共有ファイル、atomic replace)
    data = {}
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                data = json.load(f)
        except Exception:
            data = {}
    data[str(args.n)] = rec
    tmp = args.out + f".tmp{args.n}"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    os.replace(tmp, args.out)
    print(f"[theta N={args.n}] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
