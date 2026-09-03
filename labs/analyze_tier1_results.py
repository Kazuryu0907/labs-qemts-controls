"""LABS Tier 1-1 / 1-2 統合解析。

論文規約に厳密準拠(既存 analyze_seed_bootstrap.py / _paired.py / analyze_window_kappa.py
の手法・関数を再利用):
  - eval-count TTS を主単位(step も併記)
  - per-N の rep_medians_eval から median-of-rep-medians を log-linear refit(切片あり)
  - replicate 二段 bootstrap B=5000(各 N の 50 rep_median を復元抽出 → median → refit)
  - Δκ は共通乱数下(replicate idx を条件間で共有)の paired 差

系列構成:
  QD(SV混成)  : N27-29 = dcqo_QD.json(statevector) + N30-37 = inject_mps_QD_n30-37.json
  QD(MPS統一) : N27-29 = inject_mps_QD_n27-29.json + N30-37 = inject_mps_QD_n30-37.json
  EM           : N27-29 = dcqo_EM.json + N30-37 = inject_mps_EM_n30-37.json
  C0/C1        : seedabl_C0.json / seedabl_C1.json(N27-37 単一ファイル)

出力:
  results/labs/tier11_kappa_qd_fullwindow.json
  results/labs/tier12_chi_ladder.json
使い方: <python> labs/analyze_tier1_results.py
"""

import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "labs")
B = 5000
SEED = 20260611  # 既存規約と同じ乱数種


# ---- 既存スクリプトと同一の関数 -------------------------------------------
def loglinear_kappa(ns, q):
    x = np.asarray(ns, float)
    y = np.log(np.asarray(q, float))
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(np.exp(b)), float(r2)


def boot_kappa(ns, reps, B, rng):
    """各 N の rep_medians を復元抽出 → Q0.50 → κ。B 本返す。"""
    ks = np.empty(B)
    for b in range(B):
        q = np.empty(len(ns))
        for i, rep in enumerate(reps):
            idx = rng.integers(0, len(rep), len(rep))
            q[i] = np.median(rep[idx])
        ks[b], _ = loglinear_kappa(ns, q)
    return ks


def paired_boot(ns, reps0, reps1, B, rng):
    """replicate idx を両条件で共有して Δκ_b = κ1 - κ0 を B 本返す。"""
    dks = np.empty(B)
    for b in range(B):
        q0 = np.empty(len(ns))
        q1 = np.empty(len(ns))
        for i in range(len(ns)):
            R = len(reps0[i])
            idx = rng.integers(0, R, R)  # 同じ idx を両条件に適用
            q0[i] = np.median(reps0[i][idx])
            q1[i] = np.median(reps1[i][idx])
        k0, _ = loglinear_kappa(ns, q0)
        k1, _ = loglinear_kappa(ns, q1)
        dks[b] = k1 - k0
    return dks


# ---- ローダ ----------------------------------------------------------------
def _rows(path):
    return json.load(open(os.path.join(ROOT, path)))["rows"]


def load_series(spec, unit):
    """spec = [(path, [n...]), ...] を連結。N 昇順で reps(np.array) を返す。
    TTS=0 は log 用に floor=1(既存規約)。"""
    perN = {}
    meta = {}
    for path, ns_want in spec:
        r = _rows(path)
        for n in ns_want:
            row = r[str(n)]
            perN[n] = np.maximum(np.asarray(row[f"rep_medians_{unit}"], float), 1.0)
            meta[n] = row
    ns = sorted(perN)
    reps = [perN[n] for n in ns]
    return ns, reps, meta


def q050(reps):
    return [float(np.median(r)) for r in reps]


def ci(arr):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(lo), float(hi)


# ---- 系列定義 --------------------------------------------------------------
SPECS = {
    "QD_sv": [("dcqo_QD.json", [27, 28, 29]), ("inject_mps_QD_n30-37.json", list(range(30, 38)))],
    "QD_mps": [("inject_mps_QD_n27-29.json", [27, 28, 29]), ("inject_mps_QD_n30-37.json", list(range(30, 38)))],
    "EM": [("dcqo_EM.json", [27, 28, 29]), ("inject_mps_EM_n30-37.json", list(range(30, 38)))],
    "C0": [("seedabl_C0.json", list(range(27, 38)))],
    "C1": [("seedabl_C1.json", list(range(27, 38)))],
}


def kappa_block(unit, rng):
    out = {}
    series = {}
    for name, spec in SPECS.items():
        ns, reps, meta = load_series(spec, unit)
        series[name] = (ns, reps, meta)
        kp, r2 = loglinear_kappa(ns, q050(reps))
        ks = boot_kappa(ns, reps, B, rng)
        lo, hi = ci(ks)
        out[name] = {
            "ns": ns, "kappa": kp, "r2": r2,
            "ci95": [lo, hi], "boot_mean": float(ks.mean()),
            "_ks": ks,
        }
    # paired Δκ
    def dk(a, b):
        nsa = series[a][0]; nsb = series[b][0]
        assert nsa == nsb, (a, b)
        d = paired_boot(nsa, series[b][1], series[a][1], B, rng)  # κ_a - κ_b
        lo, hi = ci(d)
        return {
            "point": out[a]["kappa"] - out[b]["kappa"],
            "ci95": [lo, hi],
            "P_dk_ge0": float(np.mean(d >= 0)),
            "sig": "SIG" if (hi < 0 or lo > 0) else "n.s.",
        }
    deltas = {
        "QDsv-C0": dk("QD_sv", "C0"),
        "QDsv-C1": dk("QD_sv", "C1"),
        "QDmps-C0": dk("QD_mps", "C0"),
        "QDmps-C1": dk("QD_mps", "C1"),
        "EM-C0": dk("EM", "C0"),
        "QDsv-EM": dk("QD_sv", "EM"),
        "QDmps-EM": dk("QD_mps", "EM"),
    }
    # per-N 比(Q0.50 単位)
    def q(name):
        ns, reps, _ = series[name]
        return dict(zip(ns, q050(reps)))
    qQD = q("QD_sv"); qQDm = q("QD_mps"); qEM = q("EM"); qC0 = q("C0")
    perN = {}
    for n in series["QD_sv"][0]:
        perN[n] = {
            "Q050_QDsv": qQD[n], "Q050_QDmps": qQDm[n],
            "Q050_EM": qEM[n], "Q050_C0": qC0[n],
            "QDsv/EM": qQD[n] / qEM[n], "QDsv/C0": qQD[n] / qC0[n],
            "QDmps/EM": qQDm[n] / qEM[n], "QDmps/C0": qQDm[n] / qC0[n],
        }
    # clean _ks
    clean = {k: {kk: vv for kk, vv in v.items() if kk != "_ks"} for k, v in out.items()}
    return {"kappa": clean, "deltas": deltas, "perN": perN}


# ---- B) uniformity 照合 N27-29 --------------------------------------------
def uniformity_block(rng):
    r_sv = _rows("dcqo_QD.json")
    r_mp = _rows("inject_mps_QD_n27-29.json")
    res = {}
    for unit in ("eval", "step"):
        rows = {}
        for n in (27, 28, 29):
            sv = np.maximum(np.asarray(r_sv[str(n)][f"rep_medians_{unit}"], float), 1.0)
            mp = np.maximum(np.asarray(r_mp[str(n)][f"rep_medians_{unit}"], float), 1.0)
            qsv = float(np.median(sv)); qmp = float(np.median(mp))
            # ratio MPS/SV, replicate bootstrap(各版 独立復元抽出)
            rr = np.empty(B)
            for b in range(B):
                a = mp[rng.integers(0, len(mp), len(mp))]
                c = sv[rng.integers(0, len(sv), len(sv))]
                rr[b] = np.median(a) / np.median(c)
            lo, hi = ci(rr)
            rows[n] = {
                "Q050_sv": qsv, "Q050_mps": qmp,
                "ratio_mps_over_sv": qmp / qsv, "ratio_ci95": [lo, hi],
            }
        res[unit] = rows
    # seed energy 分布(median / best) 両版
    seed = {}
    for n in (27, 28, 29):
        se_sv = np.asarray(r_sv[str(n)]["seed_energy"], float)
        se_mp = np.asarray(r_mp[str(n)]["seed_energy"], float)
        seed[n] = {
            "e_star": r_sv[str(n)]["e_star"],
            "sv": {"median_E": float(np.median(se_sv)), "best_E": float(se_sv.min()),
                   "mf_median": r_sv[str(n)]["seed_mf_median"]},
            "mps": {"median_E": float(np.median(se_mp)), "best_E": float(se_mp.min()),
                    "mf_median": r_mp[str(n)]["seed_mf_median"]},
        }
    return {"tts_ratio": res, "seed_quality": seed}


# ---- C) χ ladder N=41 ------------------------------------------------------
CHI = {
    16: ("chiscan/inject_mps_QD_n41_chi16.json", "chiscan/inject_mps_EM_n41_chi16.json"),
    32: ("inject_mps_QD_n41-47.json", "inject_mps_EM_n41-47.json"),
    48: ("chiscan/inject_mps_QD_n41_chi48.json", "chiscan/inject_mps_EM_n41_chi48.json"),
}


def chi_ladder_block(rng):
    rungs = {}
    ratio_boot = {}  # χ -> B 本の QD/EM 比(paired)
    for chi, (fqd, fem) in CHI.items():
        qd = _rows(fqd)["41"]; em = _rows(fem)["41"]
        for unit in ("eval",):  # 主単位 eval で比、step も下で
            pass
        rec = {"chi": chi}
        for unit in ("eval", "step"):
            a = np.maximum(np.asarray(qd[f"rep_medians_{unit}"], float), 1.0)
            b = np.maximum(np.asarray(em[f"rep_medians_{unit}"], float), 1.0)
            qa = float(np.median(a)); qb = float(np.median(b))
            # paired replicate bootstrap(QD/EM で idx 共有)
            rr = np.empty(B)
            for k in range(B):
                idx = rng.integers(0, len(a), len(a))
                rr[k] = np.median(a[idx]) / np.median(b[idx])
            lo, hi = ci(rr)
            rec[f"{unit}"] = {
                "Q050_QD": qa, "Q050_EM": qb,
                "ratio_QD_over_EM": qa / qb, "ratio_ci95": [lo, hi],
            }
            if unit == "eval":
                ratio_boot[chi] = rr
        se_qd = np.asarray(qd["seed_energy"], float)
        se_em = np.asarray(em["seed_energy"], float)
        rec["seed_quality"] = {
            "e_star": qd["e_star"],
            "QD": {"median_E": float(np.median(se_qd)), "best_E": float(se_qd.min()),
                   "mf_median": qd["seed_mf_median"], "reach_pct": qd.get("reach_pct")},
            "EM": {"median_E": float(np.median(se_em)), "best_E": float(se_em.min()),
                   "mf_median": em["seed_mf_median"], "reach_pct": em.get("reach_pct")},
        }
        rungs[chi] = rec
    # flatness: pairwise 差の CI(独立 bootstrap 標本差, eval 比)
    flat = {}
    chis = sorted(CHI)
    for i in range(len(chis)):
        for j in range(i + 1, len(chis)):
            ci_, cj = chis[i], chis[j]
            d = ratio_boot[ci_] - ratio_boot[cj]
            lo, hi = ci(d)
            flat[f"chi{ci_}-chi{cj}"] = {
                "point": float(np.median(ratio_boot[ci_]) - np.median(ratio_boot[cj])),
                "diff_ci95": [lo, hi],
                "consistent_within_ci": bool(lo <= 0 <= hi),
            }
    return {"rungs": rungs, "flatness": flat}


def main():
    # A) κ 全窓 (eval 主, step 併記)
    kappa = {}
    for unit in ("eval", "step"):
        rng = np.random.default_rng(SEED)
        kappa[unit] = kappa_block(unit, rng)
    tier11 = {
        "meta": {"B": B, "seed": SEED, "window": [27, 37], "unit_main": "eval",
                 "method": "median-of-rep-medians log-linear refit(切片あり), 二段 replicate bootstrap, paired Δκ 共通乱数"},
        "kappa_fullwindow": kappa,
        "uniformity_N27_29": uniformity_block(np.random.default_rng(SEED)),
    }
    out11 = os.path.join(ROOT, "tier11_kappa_qd_fullwindow.json")
    json.dump(tier11, open(out11, "w"), indent=2, ensure_ascii=False)

    # C) χ ladder
    tier12 = {
        "meta": {"B": B, "seed": SEED, "N": 41, "unit_main": "eval",
                 "chi": sorted(CHI), "method": "QD/EM Q0.50 比, paired replicate bootstrap, flatness=独立差 CI"},
        "chi_ladder": chi_ladder_block(np.random.default_rng(SEED)),
    }
    out12 = os.path.join(ROOT, "tier12_chi_ladder.json")
    json.dump(tier12, open(out12, "w"), indent=2, ensure_ascii=False)

    # コンソール要約
    print("written:", out11)
    print("written:", out12)
    ke = kappa["eval"]["kappa"]
    for name in ("C0", "C1", "QD_sv", "QD_mps", "EM"):
        v = ke[name]
        print(f"  kappa[{name}] eval = {v['kappa']:.4f}  CI{v['ci95']}  R2={v['r2']:.3f}")
    for k, v in kappa["eval"]["deltas"].items():
        print(f"  dkappa[{k}] = {v['point']:+.4f}  CI{v['ci95']}  P(>=0)={v['P_dk_ge0']:.4f}  {v['sig']}")


if __name__ == "__main__":
    main()
