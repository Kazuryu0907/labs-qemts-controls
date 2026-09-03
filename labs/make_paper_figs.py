"""LABS x QE-MTS confound 論文用の図 4 枚を生成する。

データ源: results/labs/*.json (rows[str(N)].rep_medians_eval 等)。
κ 推定: 各 N の rep_medians_eval の median を log-linear fit (np.polyfit) して
exp(slope)。TTS=0 は floor 1.0。
95%CI: replicate bootstrap B=3000、rng seed 20260611。

実行:
  uv run --with numpy,matplotlib python labs/make_paper_figs.py

出力: results/labs/figs/ に 4 図 x {PDF, PNG} = 8 ファイル。
スタイル: matplotlib のみ (seaborn 禁止)、colorblind-safe。

文献値はハードコード (出典は各行コメント、arXiv ID 明記)。
"""

import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# パス・スタイル
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA = os.path.join(REPO, "results", "labs")
FIGS = os.path.join(DATA, "figs")
os.makedirs(FIGS, exist_ok=True)

# colorblind-safe (Wong / Okabe-Ito)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PINK = "#CC79A7"
C_BLACK = "#000000"
C_GREY = "#888888"
C_RED = "#D02020"

B_BOOT = 3000
BOOT_SEED = 20260611
SINGLE = (3.4, 2.6)  # 単段幅

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "font.family": "sans-serif",
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.1,
    "savefig.dpi": 300,
})


# ---------------------------------------------------------------------------
# データロード / κ ヘルパ
# ---------------------------------------------------------------------------
def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def rep_medians(d, n, unit="eval"):
    """N=n の rep_medians を返す (TTS=0 は floor 1.0)。"""
    a = np.asarray(d["rows"][str(n)][f"rep_medians_{unit}"], float)
    return np.maximum(a, 1.0)


def ns_of(d, n0=None, n1=None):
    ns = sorted(int(k) for k in d["rows"])
    if n0 is not None:
        ns = [n for n in ns if n >= n0]
    if n1 is not None:
        ns = [n for n in ns if n <= n1]
    return ns


def kappa_point(d, n0=None, n1=None, unit="eval"):
    """点推定 κ: 各 N の rep_medians の median を log-linear fit。"""
    ns = ns_of(d, n0, n1)
    x = np.asarray(ns, float)
    y = np.array([np.log(np.median(rep_medians(d, n, unit))) for n in ns])
    slope = np.polyfit(x, y, 1)[0]
    return float(np.exp(slope))


def kappa_boot(d, rng, B=B_BOOT, n0=None, n1=None, unit="eval"):
    """replicate bootstrap で κ を B 本生成。"""
    ns = ns_of(d, n0, n1)
    x = np.asarray(ns, float)
    reps = [rep_medians(d, n, unit) for n in ns]
    out = np.empty(B)
    for b in range(B):
        y = np.empty(len(ns))
        for i, r in enumerate(reps):
            idx = rng.integers(0, len(r), len(r))
            y[i] = np.log(np.median(r[idx]))
        out[b] = np.exp(np.polyfit(x, y, 1)[0])
    return out


def kappa_ci(d, n0=None, n1=None, unit="eval", seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    pt = kappa_point(d, n0, n1, unit)
    ks = kappa_boot(d, rng, n0=n0, n1=n1, unit=unit)
    lo, hi = np.percentile(ks, [2.5, 97.5])
    return pt, float(lo), float(hi)


def seed_quality(d):
    """rows 横断 seed_mf_median の中央値 (NaN を除く)。"""
    vals = []
    for k in d["rows"]:
        v = d["rows"][k].get("seed_mf_median")
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            vals.append(v)
    return float(np.median(vals)) if vals else float("nan")


def savefig(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{stem}.{ext}"), bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# 図 1: fig_window_decay — スライディング窓 Δκ プロファイル
# ===========================================================================
def fig_window_decay():
    c0 = load("seedabl_wide_C0.json")
    c1 = load("seedabl_wide_C1_merged.json")  # replicated greedy
    c3 = load("seedabl_wide_C3.json")  # distinct pool
    n0_list = list(range(27, 36))  # 窓 [N0, N0+9], N0=27..35

    def diff_profile(dcond):
        xs, dk, lo_e, hi_e = [], [], [], []
        for n0 in n0_list:
            n1 = n0 + 9
            rng_a = np.random.default_rng(BOOT_SEED + n0)
            rng_b = np.random.default_rng(BOOT_SEED + 1000 + n0)
            ka_pt = kappa_point(dcond, n0, n1)
            k0_pt = kappa_point(c0, n0, n1)
            # 差の bootstrap: 両条件独立に復元抽出した κ の差
            ka = kappa_boot(dcond, rng_a, n0=n0, n1=n1)
            k0 = kappa_boot(c0, rng_b, n0=n0, n1=n1)
            d = ka - k0
            lo, hi = np.percentile(d, [2.5, 97.5])
            pt = ka_pt - k0_pt
            xs.append(n0)
            dk.append(pt)
            lo_e.append(pt - lo)
            hi_e.append(hi - pt)
        return np.array(xs), np.array(dk), np.array([lo_e, hi_e])

    x1, dk1, err1 = diff_profile(c1)
    x3, dk3, err3 = diff_profile(c3)

    fig, ax = plt.subplots(figsize=SINGLE)
    # QE-MTS fit window shade (N0=27,28)
    ax.axvspan(26.6, 28.4, color="0.85", zorder=0)
    ax.text(27.5, -0.155, "QE-MTS\nfit window", ha="center", va="bottom",
            fontsize=6, color="0.35")
    # y=0
    ax.axhline(0, color=C_GREY, lw=0.8, zorder=1)
    # claimed quantum Δκ
    ax.axhline(-0.13, color="0.4", lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(29.0, -0.128, "claimed quantum $\\Delta\\kappa$ (QE-MTS)",
            ha="left", va="bottom", fontsize=6, color="0.3")

    ax.errorbar(x1, dk1, yerr=err1, color=C_ORANGE, marker="o", ms=4,
                capsize=2, lw=1.1, label="identical seed $\\times$100 (replicated)")
    ax.errorbar(x3 + 0.08, dk3, yerr=err3, color=C_BLUE, marker="s", ms=3.5,
                capsize=2, lw=1.1, label="100 distinct seeds (diversity preserved)")

    ax.set_xlabel("window lower edge $N_0$  (window $[N_0, N_0{+}9]$)")
    ax.set_ylabel("$\\Delta\\kappa$  (condition $-$ C0)")
    ax.set_xticks(n0_list)
    ax.set_ylim(-0.165, 0.05)
    ax.legend(loc="upper center", framealpha=0.9, handlelength=1.6)
    savefig(fig, "fig_window_decay")
    return dict(dk_repl=dict(zip(x1.tolist(), np.round(dk1, 4).tolist())),
                dk_distinct=dict(zip(x3.tolist(), np.round(dk3, 4).tolist())))


# ===========================================================================
# 図 2: fig_quality_plateau — κ vs シード品質
# ===========================================================================
def fig_quality_plateau():
    c0 = load("seedabl_C0.json")
    greedy = [
        ("seedabl_C1_M1.json", "bo1"),
        ("seedabl_C1.json", "bo100"),
        ("seedabl_C1_M1000.json", "bo1000"),
    ]
    sa = [
        ("seedabl_C2_sa10.json", "m10"),
        ("seedabl_C2_sa30.json", "m30"),
        ("seedabl_C2_sa60.json", "m60"),
        ("seedabl_C2_sa120.json", "m120"),
    ]
    sa200 = ("seedabl_C2.json", "m200")

    fig, ax = plt.subplots(figsize=SINGLE)

    # C0 reference band
    k0, lo0, hi0 = kappa_ci(c0)
    ax.axhspan(lo0, hi0, color="0.85", zorder=0)
    ax.axhline(k0, color="0.55", lw=0.8, ls=":", zorder=1)

    # QE-MTS claimed kappa
    ax.axhline(1.24, color="0.4", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.text(6.4, 1.245, "QE-MTS claimed $\\kappa$", ha="right", va="bottom",
            fontsize=6, color="0.3")

    rec = {}

    # C0 point at x=1.0 (black square)
    ax.errorbar([1.0], [k0], yerr=[[k0 - lo0], [hi0 - k0]], fmt="s",
                color=C_BLACK, ms=5, capsize=2, zorder=5)
    rec["C0"] = round(k0, 4)

    # greedy (orange circles)
    for fn, lab in greedy:
        d = load(fn)
        x = seed_quality(d)
        k, lo, hi = kappa_ci(d)
        ax.errorbar([x], [k], yerr=[[k - lo], [hi - k]], fmt="o",
                    color=C_ORANGE, ms=4.5, capsize=2, zorder=5)
        rec[f"greedy_{lab}"] = round(k, 4)

    # SA (blue triangles)
    for fn, lab in sa:
        d = load(fn)
        x = seed_quality(d)
        k, lo, hi = kappa_ci(d)
        ax.errorbar([x], [k], yerr=[[k - lo], [hi - k]], fmt="^",
                    color=C_BLUE, ms=4.5, capsize=2, zorder=5)
        rec[f"sa_{lab}"] = round(k, 4)

    # SA m200 (open triangle, contaminated)
    d2 = load(sa200[0])
    x2 = seed_quality(d2)
    k2, lo2, hi2 = kappa_ci(d2)
    ax.errorbar([x2], [k2], yerr=[[k2 - lo2], [hi2 - k2]], fmt="^",
                mfc="white", mec=C_BLUE, color=C_BLUE, ms=5.5, capsize=2,
                zorder=5)
    ax.annotate("contaminated\n($N$ solved by seed)", xy=(x2, k2),
                xytext=(x2 - 0.2, k2 - 0.045), fontsize=6, color="0.3",
                ha="center", va="top",
                arrowprops=dict(arrowstyle="->", lw=0.6, color="0.4"))
    rec["sa_m200"] = round(k2, 4)

    # plateau band 1.371-1.384
    ax.axhspan(1.371, 1.384, color=C_GREEN, alpha=0.12, zorder=0)
    ax.annotate("", xy=(0.85, 1.384), xytext=(0.85, 1.371),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=C_GREEN))
    ax.text(1.0, 1.353, "plateau\n1.371–1.384", fontsize=6,
            color=C_GREEN, va="center", ha="left")

    # QD full-window measured point (red star) — from committed Tier-1 JSON
    tier11 = load("tier11_kappa_qd_fullwindow.json")
    qd = tier11["kappa_fullwindow"]["eval"]["kappa"]["QD_sv"]
    kqd, loqd, hiqd = qd["kappa"], qd["ci95"][0], qd["ci95"][1]
    ax.errorbar([6.0], [kqd], yerr=[[kqd - loqd], [hiqd - kqd]], fmt="*",
                color=C_RED, mfc=C_RED, mec=C_RED, ms=11, capsize=2.5,
                lw=1.2, zorder=6)
    ax.annotate("DCQO (measured,\nfull window)", xy=(6.0, kqd),
                xytext=(4.55, 1.462), fontsize=6, color=C_RED,
                ha="center", va="center",
                arrowprops=dict(arrowstyle="->", lw=0.6, color=C_RED))
    rec["QD_fullwindow"] = round(kqd, 4)

    ax.set_xlabel("seed quality (median merit factor; random $\\approx$ 1)")
    ax.set_ylabel("scaling exponent $\\kappa$")
    ax.set_xlim(0.4, 7.0)
    ax.set_ylim(1.225, 1.49)

    handles = [
        Line2D([], [], marker="s", color=C_BLACK, ls="", ms=5, label="C0 random"),
        Line2D([], [], marker="o", color=C_ORANGE, ls="", ms=4.5, label="greedy best-of-$M$"),
        Line2D([], [], marker="^", color=C_BLUE, ls="", ms=4.5, label="SA best-of-100"),
        Line2D([], [], marker="^", color=C_BLUE, mfc="white", ls="", ms=5.5, label="SA $m{=}200$ (contam.)"),
        Line2D([], [], marker="*", color=C_RED, ls="", ms=9, label="DCQO measured $[27,37]$"),
    ]
    ax.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.30),
              framealpha=0.9, handlelength=1.2, ncol=2, columnspacing=1.0)
    savefig(fig, "fig_quality_plateau")
    return rec


# ===========================================================================
# 図 3: fig_smalln_penalty — per-N TTS 比 (機構)
# ===========================================================================
def fig_smalln_penalty():
    c0 = load("seedabl_wide_C0.json")
    c1 = load("seedabl_wide_C1_merged.json")
    c3 = load("seedabl_wide_C3.json")
    ns = ns_of(c0)  # 27..44

    def ratio_profile(dcond):
        xs, r, lo_e, hi_e = [], [], [], []
        for n in ns:
            rc = rep_medians(dcond, n)
            r0 = rep_medians(c0, n)
            pt = np.median(rc) / np.median(r0)
            rng = np.random.default_rng(BOOT_SEED + n)
            boots = np.empty(B_BOOT)
            for b in range(B_BOOT):
                ic = rng.integers(0, len(rc), len(rc))
                i0 = rng.integers(0, len(r0), len(r0))
                boots[b] = np.median(rc[ic]) / np.median(r0[i0])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            xs.append(n)
            r.append(pt)
            lo_e.append(pt - lo)
            hi_e.append(hi - pt)
        return np.array(xs), np.array(r), np.array([lo_e, hi_e])

    x1, r1, e1 = ratio_profile(c1)
    x3, r3, e3 = ratio_profile(c3)

    fig, ax = plt.subplots(figsize=SINGLE)
    ax.axhline(1.0, color=C_GREY, lw=0.8, zorder=1)
    ax.errorbar(x1, r1, yerr=e1, color=C_ORANGE, marker="o", ms=3.5,
                capsize=1.5, lw=1.0, label="replicated greedy ($\\times$100)")
    ax.errorbar(x3 + 0.12, r3, yerr=e3, color=C_BLUE, marker="s", ms=3,
                capsize=1.5, lw=1.0, label="distinct pool (100 seeds)")
    ax.set_xlabel("problem size $N$")
    ax.set_ylabel("median TTS ratio  (cond / C0)")
    ax.set_ylim(0.8, 2.0)
    ax.set_xticks(range(27, 45, 2))
    ax.legend(loc="upper right", framealpha=0.9, handlelength=1.6)
    savefig(fig, "fig_smalln_penalty")
    return dict(repl=dict(zip(x1.tolist(), np.round(r1, 3).tolist())),
                distinct=dict(zip(x3.tolist(), np.round(r3, 3).tolist())))


# ===========================================================================
# 図 3b: fig_repl_penalty — 複製ペナルティの N 依存 (IPSJ labs_hpc 専用)
#   上段は図 3 と同じ cond/C0 プロファイル、下段が本題の C1/C3。
#   C1 と C3 はシード品質が同じで複製の有無だけが違うので、この比が
#   「複製そのものの効果」になる。共通乱数なので paired bootstrap。
# ===========================================================================
REPL_BANDS = [(27, 32), (33, 40), (41, 44)]


def fig_repl_penalty():
    c0 = load("seedabl_wide_C0.json")
    c1 = load("seedabl_wide_C1_merged.json")
    c3 = load("seedabl_wide_C3.json")
    ns = ns_of(c0)  # 27..44

    def repl_effect(nlist, B=B_BOOT, seed=BOOT_SEED):
        rng = np.random.default_rng(seed)
        pairs = [(rep_medians(c1, n), rep_medians(c3, n)) for n in nlist]
        R = len(pairs[0][0])
        pt = [float(np.median(a) / np.median(b)) for a, b in pairs]
        gm = float(np.exp(np.mean(np.log(pt))))
        boot = np.empty(B)
        for b in range(B):
            idx = rng.integers(0, R, R)   # paired: 同じ replicate を両条件で引く
            lg = sum(np.log(np.median(a[idx]) / np.median(bb[idx]))
                     for a, bb in pairs)
            boot[b] = np.exp(lg / len(pairs))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return pt, gm, float(lo), float(hi)

    def cond_over_c0(dcond):
        xs, r, lo_e, hi_e = [], [], [], []
        for n in ns:
            rc, r0 = rep_medians(dcond, n), rep_medians(c0, n)
            pt = np.median(rc) / np.median(r0)
            rng = np.random.default_rng(BOOT_SEED + n)
            boots = np.empty(B_BOOT)
            for b in range(B_BOOT):
                ic = rng.integers(0, len(rc), len(rc))
                i0 = rng.integers(0, len(r0), len(r0))
                boots[b] = np.median(rc[ic]) / np.median(r0[i0])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            xs.append(n); r.append(pt); lo_e.append(pt - lo); hi_e.append(hi - pt)
        return np.array(xs), np.array(r), np.array([lo_e, hi_e])

    x1, r1, e1 = cond_over_c0(c1)
    x3, r3, e3 = cond_over_c0(c3)
    per_n, _, _, _ = repl_effect(ns)
    bands = []
    for lo_n, hi_n in REPL_BANDS:
        _, gm, lo, hi = repl_effect([n for n in ns if lo_n <= n <= hi_n])
        bands.append((lo_n, hi_n, gm, lo, hi))

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(SINGLE[0], SINGLE[1] * 1.62), sharex=True,
        gridspec_kw=dict(height_ratios=[1.0, 0.85], hspace=0.12))

    ax.axhline(1.0, color=C_GREY, lw=0.8, zorder=1)
    ax.errorbar(x1, r1, yerr=e1, color=C_ORANGE, marker="o", ms=3.5,
                capsize=1.5, lw=1.0, label="replicated greedy ($\\times$100)")
    ax.errorbar(x3 + 0.12, r3, yerr=e3, color=C_BLUE, marker="s", ms=3,
                capsize=1.5, lw=1.0, label="distinct pool (100 seeds)")
    ax.set_ylabel("median TTS ratio\n(cond / C0)")
    ax.set_ylim(0.8, 2.0)
    ax.legend(loc="upper right", framealpha=0.9, handlelength=1.6)

    ax2.axhline(1.0, color=C_GREY, lw=0.8, zorder=1)
    ax2.plot(ns, per_n, color=C_PINK, marker="D", ms=3, lw=1.0, zorder=3,
             label="replication effect (C1 / C3)")
    for lo_n, hi_n, gm, lo, hi in bands:
        ax2.fill_between([lo_n - 0.4, hi_n + 0.4], [lo, lo], [hi, hi],
                         color=C_BLACK, alpha=0.13, lw=0, zorder=1)
        ax2.plot([lo_n - 0.4, hi_n + 0.4], [gm, gm], color=C_BLACK,
                 lw=1.3, zorder=2)
        ax2.annotate(f"{gm:.2f}", xy=((lo_n + hi_n) / 2, hi),
                     xytext=(0, 2.5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7)
    ax2.set_xlabel("problem size $N$")
    ax2.set_ylabel("TTS ratio\n(C1 / C3)")
    ax2.set_ylim(0.8, 1.75)
    ax2.set_xticks(range(27, 45, 2))
    ax2.legend(loc="upper right", framealpha=0.9, handlelength=1.6)

    savefig(fig, "fig_repl_penalty")
    return dict(per_n=dict(zip(ns, [round(v, 3) for v in per_n])),
                bands=[dict(n_lo=a, n_hi=b, gm=round(g, 3),
                            ci=[round(lo, 3), round(hi, 3)])
                       for a, b, g, lo, hi in bands])


# ===========================================================================
# 図 4: fig_softness — κ フォレストプロット
# ===========================================================================
def fig_softness():
    c0 = load("seedabl_C0.json")
    wide_c0 = load("seedabl_wide_C0.json")
    s_kipu = load("strong_random_kipu.json")
    s_jpm = load("strong_random_jpm.json")

    # ours (bootstrap CI)
    k_c0, lo_c0, hi_c0 = kappa_ci(c0)
    k_kipu, lo_kipu, hi_kipu = kappa_ci(s_kipu)
    k_jpm, lo_jpm, hi_jpm = kappa_ci(s_jpm)
    k_w_full, lo_w_full, hi_w_full = kappa_ci(wide_c0, 27, 44)
    k_w_3544, lo_w_3544, hi_w_3544 = kappa_ci(wide_c0, 35, 44)

    # rows: (label, kappa, lo, hi, color, note, is_lit)
    # 文献値ハードコード: arXiv:2511.04553 (QE-MTS confound 対象論文) Fig 2 / 本文
    # JPMorgan GPU-MTS: arXiv:2406.xxxxx 系 wall-clock [50,98] (別プロトコル)
    rows = [
        ("QE-MTS paper, MTS baseline [27,37]", 1.365, 1.36, 1.37, "0.45", "", True),
        ("QE-MTS paper, QE-MTS [27,37]", 1.24, 1.23, 1.25, C_ORANGE, "", True),
        ("ours faithful reimpl. [27,37]", k_c0, lo_c0, hi_c0, C_BLUE, "", False),
        ("independent strong impl., Kipu tenure [27,37]", k_kipu, lo_kipu, hi_kipu, C_GREEN, "", False),
        ("independent strong impl., JPM tenure [27,37]", k_jpm, lo_jpm, hi_jpm, C_GREEN, "", False),
        ("ours, window [27,44]", k_w_full, lo_w_full, hi_w_full, C_PINK, "", False),
        ("ours, window [35,44]", k_w_3544, lo_w_3544, hi_w_3544, C_PINK, "", False),
        ("JPMorgan GPU-MTS [50,98], wall-clock", 1.313, 1.296, 1.330, "0.6",
         "different protocol", True),
    ]

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    # top-to-bottom: row 0 at top
    ypos = list(range(len(rows)))[::-1]
    for y, (lab, k, lo, hi, col, note, is_lit) in zip(ypos, rows):
        ax.errorbar([k], [y], xerr=[[k - lo], [hi - k]], fmt="o", color=col,
                    ms=4.5, capsize=2.5, lw=1.1,
                    mfc=col, mec=col)
        if note:
            ax.text(k, y - 0.34, note, fontsize=5.5, color="0.4", ha="center",
                    va="top")

    # QE-MTS claimed kappa vline
    ax.axvline(1.24, color="0.4", lw=0.8, ls=(0, (4, 3)), zorder=0)

    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.2)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("scaling exponent $\\kappa$")
    ax.set_xlim(1.20, 1.62)
    ax.tick_params(axis="y", length=0)
    savefig(fig, "fig_softness")
    return dict(c0=round(k_c0, 4), kipu=round(k_kipu, 4), jpm=round(k_jpm, 4),
                wide_full=round(k_w_full, 4), wide_3544=round(k_w_3544, 4),
                c0_ci=[round(lo_c0, 4), round(hi_c0, 4)])


# ===========================================================================
# 図 5: fig_mps_crossover — MPS 直接測定で N=41-47 の交差を反証
# ===========================================================================
def fig_mps_crossover():
    """元論文が外挿で主張した N≈47 量子優位交差を、MPS-DCQO シードで直接測定。
    QD(量子 MPS シード K=100 複製)vs EM(エネルギー一致古典シード K=100 複製)、
    共通乱数、R50×S50、budget=200M。両者 TTS は全 N で区別不能=交差なし。
    """
    qd = load("inject_mps_QD_n41-47.json")
    em = load("inject_mps_EM_n41-47.json")
    ns = [41, 43, 45, 47]

    def q50(a):
        # 論文の二段 Q50 推定器と一致 (bench_dcqo_inject.quantile, q=0.5):
        # sorted[int(0.5*(m-1)+0.5)]。np.median (偶数で中間2値平均) とは別。
        ys = np.sort(a)
        m = len(ys)
        return float(ys[min(int(0.5 * (m - 1) + 0.5), m - 1)])

    def med_ci(d, n):
        a = rep_medians(d, n)
        rng = np.random.default_rng(BOOT_SEED + n)
        idx = rng.integers(0, len(a), (B_BOOT, len(a)))
        bs = np.array([q50(a[i]) for i in idx])
        return q50(a), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    def ratio_ci(n):
        q = rep_medians(qd, n)
        e = rep_medians(em, n)
        rng = np.random.default_rng(BOOT_SEED + 1000 + n)
        idx = rng.integers(0, len(q), (B_BOOT, len(q)))
        bs = np.array([q50(q[i]) / q50(e[i]) for i in idx])
        return q50(q) / q50(e), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    qd_m = np.array([med_ci(qd, n) for n in ns])  # (4,3): med, lo, hi
    em_m = np.array([med_ci(em, n) for n in ns])
    rr = np.array([ratio_ci(n) for n in ns])

    x = np.array(ns)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(3.4, 3.5), sharex=True,
        gridspec_kw=dict(height_ratios=[2.0, 1.0], hspace=0.12))

    # --- top: absolute median eval-TTS, QD vs EM (log y) ---
    ax1.errorbar(x - 0.12, qd_m[:, 0] / 1e6,
                 yerr=[(qd_m[:, 0] - qd_m[:, 1]) / 1e6, (qd_m[:, 2] - qd_m[:, 0]) / 1e6],
                 color=C_ORANGE, marker="o", ms=4, capsize=2, lw=1.1,
                 label="QD (quantum MPS seed)")
    ax1.errorbar(x + 0.12, em_m[:, 0] / 1e6,
                 yerr=[(em_m[:, 0] - em_m[:, 1]) / 1e6, (em_m[:, 2] - em_m[:, 0]) / 1e6],
                 color=C_BLUE, marker="s", ms=3.5, capsize=2, lw=1.1,
                 label="EM (energy-matched classical)")
    ax1.set_yscale("log")
    ax1.set_ylabel("median eval-TTS  ($\\times 10^6$)")
    ax1.legend(loc="upper left", framealpha=0.9, handlelength=1.6, fontsize=6.3)
    ax1.text(0.97, 0.05, "claimed crossover region", transform=ax1.transAxes,
             ha="right", va="bottom", fontsize=6, color="0.4", style="italic")

    # --- bottom: QD/EM ratio with CI, line at 1 ---
    ax2.axhline(1.0, color=C_GREY, lw=0.8, zorder=1)
    # predicted divergence IF the kappa gap (1.37->1.24) were a real, quantum-
    # specific slope difference: ratio shrinks as (1.24/1.37)^(N-41), anchored at
    # the observed N=41 ratio. (1.24/1.37)^6 ~= 0.55 over the window.
    pred = rr[0, 0] * (1.24 / 1.37) ** (x - 41)
    ax2.plot(x, pred, color=C_RED, ls="--", lw=1.1, marker="v", ms=3.0,
             zorder=2, label="predicted if quantum-specific")
    ax2.errorbar(x, rr[:, 0], yerr=[rr[:, 0] - rr[:, 1], rr[:, 2] - rr[:, 0]],
                 color=C_BLACK, marker="D", ms=3.5, capsize=2, lw=1.0, zorder=3,
                 label="observed")
    # pooled CI band (geometric mean of 4 per-N ratios, paired bootstrap)
    ax2.axhspan(0.945, 1.059, color=C_GREY, alpha=0.18, zorder=0)
    ax2.set_ylabel("QD / EM")
    ax2.set_xlabel("problem size $N$")
    ax2.set_xticks(ns)
    ax2.set_ylim(0.45, 1.28)
    ax2.legend(loc="lower left", framealpha=0.9, handlelength=1.7, fontsize=5.6)
    ax2.text(0.97, 0.94, "pooled $1.005\\,[0.945,1.059]$", transform=ax2.transAxes,
             ha="right", va="top", fontsize=6, color="0.25")
    ax2.annotate("$(1.24/1.37)^{N-41}$", xy=(47, pred[-1]), xytext=(44.3, 0.52),
                 fontsize=5.8, color=C_RED, ha="left", va="center")
    savefig(fig, "fig_mps_crossover")
    return dict(
        QD=dict(zip(ns, np.round(qd_m[:, 0] / 1e6, 1).tolist())),
        EM=dict(zip(ns, np.round(em_m[:, 0] / 1e6, 1).tolist())),
        ratio=dict(zip(ns, np.round(rr[:, 0], 3).tolist())))


# ===========================================================================
if __name__ == "__main__":
    print("Generating figures into", FIGS)
    r1 = fig_window_decay()
    print("[fig1] window Δκ replicated:", r1["dk_repl"])
    print("[fig1] window Δκ distinct  :", r1["dk_distinct"])
    r2 = fig_quality_plateau()
    print("[fig2] κ by quality:", r2)
    r3 = fig_smalln_penalty()
    print("[fig3] small-N TTS ratio replicated:", r3["repl"])
    r3b = fig_repl_penalty()
    print("[fig3b] replication effect C1/C3 by band:", r3b["bands"])
    r4 = fig_softness()
    print("[fig4] forest κ:", r4)
    r5 = fig_mps_crossover()
    print("[fig5] MPS crossover QD:", r5["QD"])
    print("[fig5] MPS crossover EM:", r5["EM"])
    print("[fig5] MPS crossover ratio:", r5["ratio"])
    print("\nFiles written:")
    for f in sorted(os.listdir(FIGS)):
        print("  ", os.path.join(FIGS, f))
