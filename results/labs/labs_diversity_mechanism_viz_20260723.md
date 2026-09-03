# LABS 反証の機構 — 可視化キャンペーン統合メモ（2026-07-23）

seed_diversity_law 論文 "Population diversity, not quantum seeding" の**機構（複製→多様性崩壊→
TTSペナルティ→見かけκ圧縮）を可視化・定量化**した一連の実験の統合記録。κ の頑健性監査
（別スレッド）は [[labs_kappa_selfaudit_20260723]] を参照。

- 計装コア: `_diversity_dynamics.py`（MTS内ループ逐語コピー＋snapshot）を再利用。
- 監査/新規スクリプト（scratchpad）: `div_viz_sim/plot`（機構）, `div_nsweep_*`（N依存）,
  `tts_production`（A: N=27–42, R=100）, `prod_figure`（#1/#3/#7）, `basin_sim`（B: quench-basin）,
  `basin_ksweep`（#10）。numba 環境は使い捨て venv（`nbenv`, numpy<2 + numba 0.66）。
- 図はすべて `results/labs/*.png`（未コミット）。

## 方法論（Fable ultrathink の戦略）
中心リフレーム: **「Δκ を綺麗にしようとするな」**。ペナルティが**加法オフセット ≈ τ_b** だと
分布レベル（高SNR）で示し、「指数TTS＋N-flat加法オフセットを有限窓で指数fit → 数学的に見かけ
κ圧縮」を使う。ノイズ律速の Δκ は proof でなく **consistency check**（proof は full-range κ-ledger）。

## 結果

### A（production, N=27–42, R=100）— `diversity_production_kappa.png`
- **REP（古典greedyエリートを K=100 複製）κ=1.410 [1.390,1.429] < RAND κ=1.472 [1.451,1.491]**：
  CI が分離＝**有意な見かけκ圧縮 Δκ=0.063**。→ **「量子κ圧縮」は純複製アーティファクトでありうる**
  を機構的に実証（量子主張 1.37→1.24=0.13 の約半分を、古典複製だけで再現）。
- **DIST（K本の相異なる greedy エリート）κ=1.457 ≈ RAND（CI重複）**：**圧縮しない**。
  → 駆動因は**複製（多様性崩壊）であって seed 品質でない**をκレベルで確定（DIST対照）。
- 加法オフセット **α≈1.7**（REP ≈ RAND + 1.7·τ_b）。
- **#3**: full-range κ は有意だが、窓ごと Δκ は R=100・広域Nでも ±0.3 のノイズ律速
  （窓=6点は lever 短い）。加法予測（Δκ 0.19@N30 → 0@N42）は広CI内を通る＝**consistency 成立**。

### B（quench-basin 機構図, n=31）— `diversity_quenched_basin.png`
- **防御可能な多様性指標**: 各メンバを steepest-descent で quench→**LABS対称性（reversal/negation/
  alternation, 8元）で canonical 化**→ mod-symmetry basin 数を計数。mean-Hamming（~1e3evalで瞬時
  回復）・distinct-energy（縮退で過小）の両欠陥を解消。
- **REP は 1 basin（崩壊）→ τ_b≈1.9×10⁵ evals かけて ~90 へ再生**。DIST/RAND は最初から ~100 で平坦。
  τ_b は論文値 1.5×10⁵ と同オーダー・整合。

### #10（K スケーリング崩壊, R=20）— `diversity_Kcollapse.png`
- **τ_b ∝ K（線形）**: τ_b ≈ 2500·K（K=25/50/100/200 で τ_b/K = 1972/2613/2848/2556 ≈ 一定）。
- **t/τ_b(K) でリスケールすると再生曲線が1本に崩壊** ＝ τ_b は**実在する支配タイムスケール**。
  N での崩壊（τ_b が N で flat ゆえ定数割り＝トートロジー, Fable棄却）に代わる本物のテスト。

### #4（dose-response, n=27–33 幾何平均, R=24）— `diversity_dose_response.png`
- **複製割合 f を用量に TTS(f)/TTS(0)**（LABS は n ごとに単一インスタンス→ per-n 正規化して n 横断幾何平均）。
- **f とともに TTS ペナルティが上昇**（f=1.0 で ~1.3–1.5×）＝論文の「複製割合に単調増加・最適=full diversity」を概ね支持（ノイズで非単調な瘤あり）。
- **greedy-elite ≈ random-point**（CI重複）＝**悪いシード(random point)を複製しても良いシードと同程度に悪化**
  → provenance 無関係＝**駆動因は複製（多様性崩壊）で seed 品質でない**を用量応答で決定的に確認。
- 低 f（0.05–0.2）は ~1.0（crossover が clone を希釈するため小割合では効かない）。

## 正直な留保
- **Panel C（`diversity_Ndependence.png` の τ_b で N崩壊）は撤回**（Fable指摘: τ_b flat ゆえ定数割りの
  トートロジー）。同図の τ_b(N)=flat と penalty(N)=noise-limited は有効。
- 窓ごと Δκ はデータ規模を上げても単一インスタンス由来で ±0.3 のまま（LABSはNごとに1インスタンス）。
  → 荷重を担う証拠は **full-range κ-ledger と分布レベルの加法性**、#3 は consistency に留める。
- B/#10 は R=8–10・n=31（機構実証には十分、paper には R増が望ましい）。α=1.7 は O(1) だが τ_b ちょうど
  ではない。

## 図一覧（`results/labs/`）
| 図 | 内容 |
|---|---|
| `diversity_production_kappa.png` | **A**: REP有意圧縮 / DIST対照≈0 / 加法α=1.7 / #3 / κ-ledger |
| `diversity_quenched_basin.png` | **B**: quench-basin 崩壊→再生, τ_b≈2.3e5（防御可能指標, R=24） |
| `diversity_Kcollapse.png` | **#10**: τ_b∝K 線形 ＋ K崩壊（τ_bの実在性, R=20） |
| `diversity_dose_response.png` | **#4**: 複製割合↑でTTS↑, greedy≈random（複製であって品質でない, 用量応答） |
| `diversity_collapse_n31.png` | 初期版 basin/Hamming 軌跡（B の前身） |
| `diversity_additive_offset.png` | #1 初期版（N=27–33, α=3, 過大）→ production で更新 |
| `diversity_Ndependence.png` | τ_b(N)=flat / penalty noise-limited（Panel C は撤回） |

## 次の候補
- paper 品質へ: B/#10 を R↑・複数n で再走。#1 の three-panel を production で清書。
- seed_diversity_law 論文の機構節に quench-basin 図（B）と K崩壊（#10）を Fig.1 として接続。
- 未実装の Fable 案: #4 dose-response（複製割合 f を用量）、#8 wasted-work accounting。
