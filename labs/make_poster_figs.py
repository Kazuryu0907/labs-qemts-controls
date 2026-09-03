#!/usr/bin/env python3
"""ポスター用に、図の中の文字を大きくして焼き直す。

論文用の図 (results/labs/figs) は本文の段幅で読む前提のフォントサイズなので、
A0 ポスターに 130mm 前後で貼ると軸ラベルや凡例が読めない。data も描画コードも
make_paper_figs.py と同一のまま、rcParams と figsize だけ差し替えて
tex/labs_qemts/poster/figs へ書き出す。論文用の図は上書きしない。

  /usr/bin/python3 labs/make_poster_figs.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_paper_figs as M

# --- 出力先を差し替え（論文用の図は触らない） -----------------------------
M.FIGS = os.path.join(REPO, "tex", "labs_qemts", "poster", "figs")
os.makedirs(M.FIGS, exist_ok=True)

# --- 図の中の文字を大きく -------------------------------------------------
# 元の版面設計を壊さない範囲で相対的に約 1.45 倍。凡例は図に食い込むので控えめ。
FIG_SCALE = 1.0
plt.rcParams.update({
    "font.size": 11.5,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 9.5,
    # ヒラギノは .ttc で、matplotlib の PDF 出力だと壊れる。単一 OTF の游ゴシックを使う
    "font.family": ["YuGothic", "Hiragino Sans", "sans-serif"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,   # Type3 だと日本語フォント名が ASCII でなく埋め込みに失敗する
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.6,
    "lines.markersize": 5.5,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "savefig.dpi": 400,
})
# ポスターは「図(左) + 文(右)」の帯なので、縦長だと左右にも上下にも白が余る。
# 横長にして左の欄を隙間なく埋める (元は 3.4 x 2.6)。
M.SINGLE = (5.6, 2.5)

# figsize を直書きしている関数のために subplots を包む
_orig_subplots = plt.subplots


def _subplots(*args, **kwargs):
    fs = kwargs.get("figsize")
    if fs is not None and tuple(fs) != tuple(M.SINGLE):
        # figsize を直書きしている図 (2 段の交差図) も横長に寄せる
        kwargs["figsize"] = (fs[0] * 1.65, fs[1] * 0.92)
    return _orig_subplots(*args, **kwargs)


plt.subplots = _subplots



# --- 軸ラベル・凡例を平易な日本語へ ---------------------------------------
# 他分野の聴衆が読むので、図の中の英語の専門語をそのまま出さない。
AXIS = {
    "fig_quality_plateau": {"x": "シードの良さ（大きいほど良い）",
                            "y": "伸び率 κ（小さいほど速い）"},
    "fig_window_decay":    {"x": "測るサイズ範囲の下端",
                            "y": "改善量 Δκ（負なら速く見える）"},
    "fig_smalln_penalty":  {"x": "問題サイズ",
                            "y": "計算量の比（1 なら差なし）"},
    "fig_mps_crossover":   {"x": "問題サイズ",
                            "y_list": ["計算量（中央値）", "量子 ÷ 古典"]},
}
LEGEND = {
    "identical seed $\\times$100 (replicated)": "同じ解を 100 個コピー",
    "100 distinct seeds (diversity preserved)": "別々の解を 100 個",
    "replicated greedy ($\\times$100)": "同じ解を 100 個コピー",
    "distinct pool (100 seeds)": "別々の解を 100 個",
    "QD (quantum MPS seed)": "量子シミュレーションのシード",
    "EM (energy-matched classical)": "同じ質の古典のシード",
    "C0 random": "シードなし",
    "greedy best-of-$M$": "貪欲法のシード",
    "SA best-of-100": "焼きなましのシード",
    "SA $m{=}200$ (contam.)": "焼きなまし（除外前）",
    "DCQO measured $[27,37]$": "量子シミュレーションのシード",
    "predicted if quantum-specific": "改善が本物なら",
    "observed": "実測",
}


# 図の中の注記も日本語へ
NOTES = {
    "QE-MTS\nfit window": "先行研究が\n測った範囲",
    "claimed quantum $\\Delta\\kappa$ (QE-MTS)": "先行研究が主張する改善量",
    "QE-MTS claimed $\\kappa$": "先行研究が主張する伸び率",
    "claimed crossover region": "逆転するとされた範囲",
    "plateau\n1.371–1.384": "ほぼ横ばい",
    "contaminated\n($N$ solved by seed)": "除外前",
    "DCQO (measured,\nfull window)": "量子シミュレーションの\nシード（実測）",
    "pooled $1.005\\,[0.945,1.059]$": "統合比 1.005",
}


def _jp(text):
    return LEGEND.get(text, text)


# --- 図ごとの追加注釈 -----------------------------------------------------
def _annotate(stem, ax):
    """本文で引く数値が図のどこを指すのかを図中に明示する。"""
    if stem != "fig_smalln_penalty":
        return
    # 本文の 1.28 倍 / 0.99 倍は「コピー ÷ バラバラ」を範囲ごとに幾何平均した値。
    # どの範囲の話かが図から読めなかったので帯と注記を足す。
    ax.axvspan(26.5, 32.5, color="0.55", alpha=0.13, zorder=0)
    ax.axvspan(40.5, 44.5, color="0.55", alpha=0.13, zorder=0)
    lo, hi = ax.get_ylim()
    y = hi - (hi - lo) * 0.06
    ax.text(29.5, y, "コピー ÷ バラバラ\n= 1.28 倍", ha="center", va="top",
            fontsize=10.5, color="#B02A1F", linespacing=1.25)
    ax.text(42.5, y, "= 0.99 倍", ha="center", va="top",
            fontsize=10.5, color="#1B3A5C")

# --- ポスター用の後処理 ---------------------------------------------------
# 文字を大きくすると (1) 長い軸ラベルが図の外に出て切れる (2) 凡例がデータに
# かぶる。ポスター版だけラベルを短くし、凡例のぶん上に余白を作って保存する。
def _savefig(fig, stem):
    axes = fig.get_axes()
    ax_lab = AXIS.get(stem, {})
    for i, ax in enumerate(axes):
        for t in ax.texts:
            if t.get_text() in NOTES:
                t.set_text(NOTES[t.get_text()])
        _annotate(stem, ax)
        if ax.get_xlabel() and "x" in ax_lab:
            ax.set_xlabel(ax_lab["x"])
        if ax.get_ylabel() and "y" in ax_lab:
            ax.set_ylabel(ax_lab["y"])
        if "y_list" in ax_lab and i < len(ax_lab["y_list"]):
            ax.set_ylabel(ax_lab["y_list"][i])
        leg = ax.get_legend()
        if leg is None:
            continue
        # 通常の描画なら軸から取る (色や errorbar の見た目が保たれる)。
        # proxy artist で作られた凡例はこれで拾えないので、その時だけ
        # 凡例オブジェクトから取り出す。
        handles, labels = ax.get_legend_handles_labels()
        n_entries = len(leg.get_texts())
        if len(handles) < n_entries:
            handles = list(getattr(leg, "legend_handles",
                                   getattr(leg, "legendHandles", [])))
            labels = [t.get_text() for t in leg.get_texts()]
        labels = [_jp(x) for x in labels]
        if len(axes) == 1 and handles:
            # 単一パネルなら凡例を軸の外(下)へ。データにも軸ラベルにも被らない
            leg.remove()
            ax.legend(handles, labels, loc="upper center",
                      bbox_to_anchor=(0.5, -0.20),
                      ncol=2 if len(handles) > 3 else 1,
                      frameon=False, fontsize=10, handletextpad=0.5,
                      columnspacing=1.2, borderaxespad=0.0)
        else:
            # 複数パネルは下に出すと隣のパネルと衝突するので、その場で文字だけ差し替える
            for t in leg.get_texts():
                t.set_text(_jp(t.get_text()))
            leg.get_frame().set_alpha(0.95)
    # ポスターは PNG を貼る。matplotlib が日本語フォントを埋め込んだ PDF は
    # LaTeX に取り込むと埋め込みが壊れて文字化けするため (ghostscript の
    # アウトライン化でも復旧しない)。400dpi あれば A0 の 150mm 幅で十分。
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(M.FIGS, f"{stem}.{ext}"),
                    bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)




M.savefig = _savefig

# ポスターが使う 4 枚だけ
TARGETS = [
    ("fig_quality_plateau", M.fig_quality_plateau),
    ("fig_window_decay", M.fig_window_decay),
    ("fig_smalln_penalty", M.fig_smalln_penalty),
    ("fig_mps_crossover", M.fig_mps_crossover),
]

if __name__ == "__main__":
    for name, fn in TARGETS:
        fn()
        print(f"  {name} -> {os.path.relpath(os.path.join(M.FIGS, name + '.pdf'), REPO)}")
    print(f"done: {len(TARGETS)} figures")
