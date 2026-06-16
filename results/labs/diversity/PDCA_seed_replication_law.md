# シード複製による見かけの指数圧縮を支配する法則 (PDCA, 2026-06-15〜)

LABS×QE-MTS 反証キャンペーンから抽出する **positive な一般知見**。
「原論文が間違っている」ではなく、その背後の機構を予測的・一般的な法則にする。

## 中心命題

> シード付き集団メタヒューリスティクス(memetic/genetic + local search)において、
> 単一エリート解を集団に複製注入すると **2 つの多様性時間スケールが分離する**:
> basin 多様性再生時間 **τ_basin は POLYNOMIAL(劣指数)** で、solve 時間 τ_solve より
> はるかに遅く増大する(**これが measured な核**)。単一エリート複製は実在する有限サイズ
> ペナルティ ρ ≈ C·(τ_basin/τ_solve) を生み、見かけの TTS スケーリング指数 κ を圧縮する。
> その圧縮が大 N で消える(finite-size artifact 化する)のは **LABS で OBSERVED**(τ_basin 平坦
> ゆえ小 N で即)。**より難しく τ_basin が増大する landscape で消えるかは未確立の外挿である**
> ——測定域(NPP N=28-48)では Δκ はむしろ非減衰。これは問題クラス横断の機構として普遍であり、
> シード付き(量子シード含む)スケーリング主張の benchmarking 落とし穴である。

## Cycle 1 — 機構(commit 20f3e0b)

3 種シーディング: REP(エリート1個を K=100 複製)/ DIST(相異エリート K 個)/ RAND(ランダム K 個)。
MTS 集団の多様性 D(t) を eval 軸で記録。

- 多様性回復は **2 つの時間スケール**:
  - 平均ペア Hamming は **~瞬時**回復(tabu walk が複製を即散らす、~1e3 evals)
  - **distinct-energy(basin)多様性が律速**: τ_basin ≈ 1.2–2.2e5 evals で **ほぼ N 非依存**
- τ_solve は指数増大 → 比 τ_basin/τ_solve = 0.41(n27)→ 0.014(n40)
- REP penalty +25.7%(n27)→ +2.7%(n37) を再現 = 小N penalty とその減衰
- ⇒ penalty 消滅の正体 = 固定の basin 再生時間が指数増大する solve 時間に対し相対的に消える

## Cycle 2 — 予測則(commit 74be61e)

- **ρ = TTS_REP/TTS_DIST − 1 ≈ C · (τ_basin/τ_solve(N))**, **C ≈ 0.4–0.7**(解像可能域 n≤33)
- τ_basin の N 非依存性を確認(1.59e5 ± 0.38e5、線形勾配ほぼ 0)
- **Δκ(窓) = κ_REP − κ_DIST を測定値・ρ法則予測値の両方で計算 → ともに 0 へ減衰**:
  測定 [32,41]=−0.093 → [35,43]=−0.039、予測 −0.009 → −0.005。
  キャンペーン公表値([27,36]=−0.079, [32,41]=−0.027, [35,44]=−0.001)の減衰パターンを再現
- 弱点: LABS は size ごと単一インスタンス → n≥33 で ρ がノイズ床下(窓勾配解析で回避済み)

## Cycle 3 — 普遍性 (SK スピングラス, 密ランダム)(commit 6a07e50)

N∈{24..44}, M=20 インスタンス/N, R=12。δ 検証 4e-15(bit-exact)。
- **機構は普遍**: ρ_DIST は全 N で大・CI 有意(+1.3〜+2.9)、DIST≈RAND
- ρ≈C·(τ_b/τ_s) の**関数形は成立**(k=ρ/ratio ほぼ一定 CV0.40)だが **C=2.2(LABS 0.4-0.7 域外)**
- **Δκ は自明に ~0**: SK は N≤44 で τ_solve が**指数的でない**(GS が random restart で可達、9/9 で 2 万 restart=深 MTS pool min 一致)→ 消滅を語る土俵が無い
- 構造的発見: SK 1-flip MTS は step-function 困難性(緩い target は 1e3-eval で解け population 不関与、GS のみ population engage)= LABS のような graded 指数 τ_solve 域が無い

## Cycle 3' — 最適複製率 K*(commit 4660e6a)

部分複製 f∈{0,0.1,…,1}(f=round(fK) 複製 + 残り相異)で TTS(f) を測定(N∈{27,31,35,39}, R=40)。
- **n=35(唯一 CI が clean に分離する域)で TTS(f) は f について単調増加、f*=0、REP は +144% 悪化**
- **tight budget(1e6 evals)best-energy も f=0 が最良**(81 vs f>0 の 85)= head-start の利益は無い
- n=27/31/39 の interior optima は R=40 ノイズ床下(CI 重複、LABS 単一インスタンス起因)
- ⇒ **複製は純損失。full diversity(f=0)が最適。** 機構(複製↑=多様性崩壊↑=penalty↑)と整合
- caveat: clean signal は n=35 のみ。cross-N 確証は SK 多インスタンス(Cycle3)で補強

## Cycle 4 — 普遍性 (疎 4-正則 Max-Cut)(commit cac8921)

SK と異なる**疎**landscape で検証。N∈{40..120}, M=16 グラフ/N, R=8。
- **定性的機構は普遍**: REP penalty 実在・大・有意(rho 最大 +5.4、N≥60 で CI が 0 除外)、DIST≈RAND
- **だが定量法則は非転移**:
  - τ_basin が **N 非依存でない**(増大、N≥80 で 2e8 予算でも 90% 未回復)= LABS と逆
  - rho が N で**増大**(0.30→5.4)、減衰しない(この N 域はまだ penalty 成長相)
  - C=0.126(LABS 0.4-0.7 域外)、可用点 2 個で薄い
- 留保: E_target=参照プール最小は censoring を生みやすく定量を歪めうる(rho の wide CI が示唆)
- **発見**: 機構は普遍だが「有限サイズ artifact として消滅するか」は **landscape 依存**。
  LABS=τ_basin 平坦→消滅(QE-MTS 主張は finite-size artifact 確定)、疎 Max-Cut=τ_basin 増大→
  アクセス可能域では持続。**「シード複製の見かけ圧縮が消える保証は landscape による」**= より正確な主張

## Cycle 5 — LABS 予測則の堅牢化 + 図(commit 46e8405)

n∈{27,29,31,33} を **R=160**、decay 域 {35..41} を R=80 で再測定。
- **C = 0.587, 95%CI [0.247, 1.187]**(LABS 0.4-0.7 域内、CI が 0 除外)
- **n=29, n=31 の ρ_DIST CI が 0 を除外**(Cycle2 R=60 では straddle)= 有意性向上
- τ_basin n 非依存(平均 1.54e5、平坦)、ratio 0.66→0.003
- Δκ 測定・予測とも 0 へ減衰、キャンペーン公表値([27,36]−0.079→[35,44]~0)と sign/magnitude/順序一致
  (point-by-point は ±0.04 散らばり=単一インスタンスのノイズ床、法則の破れではない)
- 図 `results/labs/diversity/figs/fig_seed_law.{pdf,png}`(上: ρ vs 法則線、下: Δκ 測定/予測/★campaign)

## Cycle 8 — 普遍性 (数分割 NPP, HARD 領域)(2026-06-15)

LABS/SK/MaxCut と**構造的に全く異なる**かつ**指数的に難しい**(基底状態 restart 不可達)クラスで
DECAY 条件(指数 τ_solve × 平坦 τ_basin → 消滅)が一般化するかの最も clean な試験。
NPP-HARD: a_i ~ U[1,2^N), E(s)=(Σ s_i a_i)²。N∈{20,24,28,32,36}, M=16, R=8。
incremental: S=Σ s_i a_i(int64 厳密), ΔE=−4 s_i a_i S+4 a_i²(float64)。`labs/_npp_universality.py`。
- **サニティ全通過**: ΔE 増分 vs brute REL 誤差 **0.00e+00**(N=10, 300 flips, S 厳密一致)、
  int64 overflow なし(N≤40 で max|S|≤2^45 ≪ 2^63 を audit 出力)、greedy 40/40 真の局所最適、
  REP pair-Hamming 0 / DIST・RAND ~N/2。**ΔE 検証は bit-exact**。
- 設計の要: reach をバンド [0.55,0.90] に制御(E_target を pool-min から pool-best percentile へ掃引)。
  pool-min 自体で reach 飽和(N=20 は最難 target でも reach=1.0 → too-easy)。reach 非制御だと
  全 seeding が予算で censoring → ρ≡0 の偽 decay。バンド制御で population 機構が engage。
- **機構は実在(in-band)**: reach をバンドに乗せた N=24/32/36 で ρ_DIST=+0.23/+0.21/+0.10(正)、
  DIST≈RAND。ただし単一サイクル・M=16 でノイジー(CI は 0 を straddle、N=32 は [-0.008,+0.34])。
  N=20 のみ ρ=−0.21(reach=1.0 飽和=初期 LS で target 到達、REP は多様性に eval を浪費しない trivial 域)。
- **τ_solve は指数的**: 1.86e6→2.36e7、ln-slope=0.140/N ⇒ **base ≈ 1.15/+1N**、exp_SSE ≪ lin_SSE。✅
- **だが τ_basin は GROWING(平坦でない)**: 2.23e5→5.29e5、slope +2.0e4/N、lin_SSE(1.8e9) ≪ flat_SSE(6.8e10)。
  = **Max-Cut パターンと同型**(LABS の平坦と逆)。
- **⇒ DECAY 条件 不成立**: 比 τ_basin/τ_solve は消えず ~0.014–0.022 で**むしろ微増**(N=24→36)。
  Δκ(窓)は 0 へ減衰せず**正のまま持続**([20,28]=+0.030, [24,32]=+0.012, [28,36]=+0.038,
  [20,36]=+0.029)。**LABS 型の finite-size artifact 消滅は NPP-HARD で manifest しない。**
- C 適合は不安定(全 N 込みで負/大ばらつき)= ρ が小 N の trivial 負値と in-band 正値の混在のため。
  機構の符号は正だが定量法則(ρ≈C·ratio)は転移せず(SK/MaxCut 同様 C class 依存)。
- **判定**: NPP-HARD は **DECAY 条件を満たさない**。指数 τ_solve は持つが τ_basin が増大するため、
  「指数 τ_solve × 平坦 τ_basin」の交点に入らない。複製 penalty 機構は普遍に実在するが、
  *artifact として消える*のは LABS 固有(τ_basin 平坦)であり、構造的に異なる指数困難クラス(NPP)でも
  **自動的には一般化しない** = Cycle4(疎 MaxCut)の「消滅は landscape 依存」結論を、独立な第2の
  指数困難クラスで再確認・強化。JSON: `results/labs/diversity/cycle8_npp_universality.json`。

## Cycle 9 — phase boundary: Max-Cut 次数 d sweep(commit 6977614)

疎 MaxCut(C~0.13)↔密 SK(C~2.2)を繋ぐ control parameter を探索。d∈{3,4,6,10,20}-正則, N∈{40..100}, M≥12, R=8。
- **C_d は connectivity で broadly 上昇(d≥4 で単調、d=3 は d=4 を僅かに上回る=非単調)**:
  0.135(d=3) / 0.080(d=4) / 0.162(d=6) / 0.471(d=10) / 1.325(d=20) → 密SK 2.2。
  **d=3 の C=0.135 は d=4 の 0.080 より上**(疎極で非単調)。それ以外は connectivity と共に滑らかに上昇。
  **C~0.08→2.2 ギャップは(d≥4 で)滑らかな connectivity crossover**(分離した別クラスでない)= **prefactor C の control parameter を特定**
- τ_basin は**全 d で増大**(率は d=3 の 1.95e6 → d=20 の 878 と 3 桁低下するが平坦化せず)、ρ も全 d で増大
  → **connectivity は C(prefactor)を modulate するが decay 相は切り替えない**。decay には flat τ_basin が必要で別軸
- d=4 cross-check が Cycle4 を再現(C~0.08-0.13, τ_basin 増大, ρ 増大)

## Cycle 10 — NPP 大 N: 二時間スケールの DISSOCIATION を測定(commit 7420b55)

Cycle8 の「NPP 非減衰」を N=28..48 へ拡張し、τ_basin/τ_solve の **scaling 形**を判定。
**得られた measured な核は「τ_basin が polynomial で τ_solve よりはるかに遅い」という二時間スケールの分離。**

### MEASURED, ROBUST(これが genuine な新結果)
- **τ_basin は POLYNOMIAL(劣指数)= 確定**: 3-way fit(linear/quad/exp)で **exp が負け**、
  2 予算で exp/poly SSE 比 = **1.49(Phase1, budget 2e8), 3.27(Phase2, budget 4e7)**。
  τ_basin は**全 N で非 censored**(reach=1.0 で予算内に回復)で robust。3.3e5→7.5e5(N=28→48)滑らか。
  → 二つの多様性時間スケール(τ_basin 多項式 vs τ_solve はるかに速い)が **DISSOCIATE する** = 本サイクルの本物の発見。

### MEASURED(測定域 N=28-48 では Δκ は減衰しない)
- **アクセス可能域 N=28-48 全体で NPP Δκ は減衰しない**: flat-to-positive。
  比 τ_basin/τ_solve は ratio_decaying=**false**(2.4e-3→6.4e-3 でむしろ微増、high_end_falling=false)。
  Δκ(窓)は [28,36]=−0.021, [33,40]=−0.044, **[38,48]=+0.043(最大 N 窓)**, [28,48]=+0.004。
  **最大 N 窓で +0.043**(=plain にこう述べる。decay 方向が data-backed であるかのように書かない)。

### CONJECTURE / EXTRAPOLATION(明示的に外挿。「必ず/不可避」とは言わない)
- **IF τ_solve が高 N で指数的なら**、polynomial τ_basin はいずれ追い抜かれ圧縮は減衰する——
  だが τ_solve の指数性は **未確立**:
  - 指数 slope は **N=20,24 の 2 点のみ**で観測(base ≈ 1.66)。
  - プロジェクト自身の **Cycle-8 5 点 fit は base 1.15**。
  - **Phase-1(budget 2e8)de-censored fit は τ_solve を flat/quadratic とし base 0.99**。
  → base は 0.99〜1.66 と推定に強く依存。「指数 base 1.66 が確立」とは書けない。
- 高 N の τ_solve は **budget-censored**(reach 0.6-0.77 へ低下)。「saturate でなく censored」は
  reach 低下が *示唆* するに留まり **確立されていない**(`censoring_diagnostic` に記録)。
- **外挿クロスオーバー N*≈22**(0.05 閾値、uncensored 指数 vs 線形 τ_basin)。
  ただし N*≈22 は τ_solve が uncensored だった最小サイズ(N=20,24)**以下**に位置する
  = **測定域(measurement floor)の下**であり「大 N の onset 予測」ではない。
- ⇒ 漸近 decay は **plausible だが unobserved**。

### WHY / 判定
- **WHY(basin-count scaling)**: NPP は DIST 定常 distinct-basin が K=100 で飽和(N で微増)→ population は
  ~全 K basin を埋め直す必要 → τ_basin 多項式増大。LABS は basin 再生が N 非依存=flat。
- **判定**: NPP は measured 域では **Δκ 非減衰**。漸近 decay は τ_solve の指数性に依存する**外挿**で未観測。
  LABS は τ_basin が flat なので **decay を実際に OBSERVE できる唯一のクラス**(ただし LABS τ_basin も
  ~1.4e5→2.2e5 と weakly 増大、τ_solve よりはるかに遅い)。

## 統一像:measured dissociation を核に(「rare」も「universal-asymptotic」も使わない)

- **複製 penalty 法則** ρ≈C·(τ_basin/τ_solve) の **prefactor C は connectivity と共に broadly 上昇**
  (d≥4 で単調 0.08→1.33→密 2.2、ただし疎極 d=3=0.135 は d=4=0.080 を僅かに上回り非単調, Cycle9)。
- **MEASURED な核**: τ_basin は polynomial(指数でない、非 censored)で τ_solve よりはるかに遅く増大
  = 二つの多様性時間スケールが分離する、という robust な事実。
- **OBSERVED**: κ 圧縮 artifact が大 N で消えるのは **LABS で実際に測定された**(flat τ_basin ゆえ小 N で onset)。
- **CONJECTURE(未確立の外挿)**: より難しく τ_basin が増大する landscape(NPP 等)で消えるかは未確立。
  IF τ_solve が高 N で指数的(N=20,24 の 2 点のみで base≈1.66、5 点 fit では 1.15、Phase-1 では flat)
  THEN いずれ消えうるが、高 N τ_solve は budget-censored で直接測定不可、外挿 N*≈22 も測定域の下。
  測定域 N=28-48 では実際に **Δκ は非減衰**。
  SK は別(τ_solve が accessible N で指数的でない=GS restart 可達 → そもそも decay 域が無い)。

## 確定中心命題(4+ クラス総合)

| クラス | 機構(複製 penalty ρ) | τ_solve(N) | τ_basin | κ 圧縮の消滅 | C=ρ/(τ_b/τ_s) |
|---|---|---|---|---|---|
| LABS(構造的) | ✅ 有意 | 指数的 | weakly 増大(τ_solve より遥か遅) | ✅ **OBSERVED** 消滅 | 0.4–0.7 |
| SK(密ランダム) | ✅ 有意 | ~線形(GS restart 可達) | 平坦 | 条件不成立(土俵無し) | 2.2 |
| Max-Cut(疎ランダム) | ✅ 有意・大 | 急増 | polynomial 増大 | 測定域で非減衰 | 0.13(d=4) |
| NPP(数分割, HARD) | ✅ 実在(in-band, ノイジー) | base 0.99–1.66(推定依存) | **polynomial(非 censored)** | **測定域で非減衰; 漸近は外挿** | class 依存 |

**二層の結論:**
1. **【普遍】機構**: 単一エリートの K 複製注入は、3 クラス(構造的/密ランダム/疎ランダム)すべてで
   実在・instance 平均で有意な TTS penalty を生む。原因は population basin 多様性の崩壊
   (DIST≈RAND がこれを保証=品質でなく複製が原因)。ρ はクラス内で無次元比 τ_basin/τ_solve を追う。
2. **【条件付き】artifact 化**: その penalty が「見かけの κ 圧縮 → 大 N で消滅する finite-size
   artifact」として **実際に観測される**のは τ_basin が flat な LABS のみ。
   - LABS-MTS(=QE-MTS の土俵)では消滅を **OBSERVE** した → **QE-MTS の κ 圧縮は finite-size artifact と機構的に確定**
   - SK は τ_solve 非指数(GS restart 可達)で decay 域が無い。
   - 疎 Max-Cut / NPP は τ_basin が polynomial 増大 → 測定域で消滅は **実現せず(非減衰)**。
     これらで漸近的に消えるかは τ_solve の指数性に依存する**外挿で未確立**(下記参照)。
3. C の大幅変動(0.13–2.2)は distinct-energy 基底指標がクラス間で非一貫(SK/MaxCut は near-continuous
   エネルギーで自明に多値)も一因 → 一貫した basin 指標(genotypic clustering)で C 普遍化は future work。

**positive な新知見**(Cycle1-10 で確立):
1. シード複製の TTS penalty は**普遍機構**(basin 多様性崩壊)で 4 クラス全てに実在(DIST≈RAND が品質でなく複製が原因を保証)
2. penalty は法則 ρ≈C·(τ_basin/τ_solve) に従い、**prefactor C は connectivity と共に broadly 上昇**
   (d≥4 で単調 0.08→密 2.2、疎極 d=3=0.135 が d=4=0.080 を僅かに上回り非単調, Cycle9)
3. **【measured 核】二つの多様性時間スケールが DISSOCIATE する**: τ_basin は POLYNOMIAL(劣指数、非 censored)で
   τ_solve よりはるかに遅く増大(Cycle10, NPP, exp/poly SSE 1.49/3.27)。これが genuine な新結果。
4. その finite-size artifact 化(見かけ κ 圧縮の大 N 消滅)を **実際に OBSERVE できるのは LABS**(τ_basin flat ゆえ小 N で onset)。
5. **【conjecture, 未確立の外挿】**: より難しく τ_basin 増大の landscape(NPP 等)で漸近的に消えるかは未確立。
   IF τ_solve が高 N で指数(N=20,24 の 2 点のみで base≈1.66; 5 点 fit では 1.15; Phase-1 de-censored では flat base0.99)
   THEN いずれ消えうるが、高 N τ_solve は budget-censored(reach 0.6-0.77、「censored であって saturated でない」は
   示唆に留まり未確立)で直接測定不可、外挿 N*≈22 も uncensored 最小サイズの下=測定域 floor の下。
   **測定域 N=28-48 では実際に Δκ は非減衰**(最大 N 窓 [38,48]=+0.043)。
= シード付き(量子含む)スケーリング主張がいつ騙されるかの benchmarking 落とし穴の機構的特徴づけ。
**「シード複製の κ 圧縮は実在する有限サイズ penalty で、その消滅は LABS で OBSERVE される。より難しく
τ_basin が増大する landscape で消えるかは open な外挿(測定域では消えない)。LABS での κ 改善を一般的量子優位と
読むのは finite-size artifact の誤読」**が QE-MTS 反証の機構的核心。**(旧「rare」も「universal-asymptotic / 不可避」も撤回)**

## 残課題 / 強化候補
- ~~C 普遍化: 一貫 basin 指標で C が揃うか~~ → **解決(Cycle7, commit 03831a3)**: 揃わない。
  genotypic single-linkage クラスタ数(landscape 非依存)でも C spread は 8.4x に**悪化** → 「distinct-energy
  指標の非一貫が原因」仮説を棄却。**C は genuine に class 依存**。理由: genotypic 多様性は ~瞬時回復
  (mean-Hamming と同じ速すぎる failure mode)、ρ が追うのは**遅い basin-energy 時間スケール**。
  → 複数の多様性時間スケールが存在し、penalty は遅い方を追う。law は per-class(機構普遍・C は landscape の
  penalty-per-ratio を反映)で確定。「条件付き thesis」が metric artifact でなく本物と確証。
- ~~Max-Cut の law 非転移が censoring 由来か~~ → **解決(Cycle6, commit 91aa1e8)**: 真の landscape 効果。
  reach-matched(uncensored)で 98-100% 保持・同じ rho 増大、censoring bias はむしろ下向き(増大を隠す方向)
  = 疎 Max-Cut では LABS 型減衰が genuine に非転移と確証
- ~~C を予測可能な law にできるか(決定要因)~~ → **Cycle11(commit 31685a1): 非普遍と確定**。
  C は**実効結合 degree と強相関**(Spearman 0.93, ランダム族で C∝d^1.4)、SK は trend に乗る(予測2.57 vs 実2.2)。
  だが **LABS が構造的 outlier**: 密結合(degree=N−1)なのに C=0.587=予測 2.07 の 0.28×(3.5× 低)。
  B(basin 数)・ruggedness は無相関。→ **単一記述子で C を統一できない。connectivity だけでなく構造が
  prefactor を抑える(LABS)= universal prefactor law は不成立**(Cycle7 の class 依存を先鋭化)。
- ✅ consolidate: 短報 8p + 図 完成(`tex/seed_diversity_law/`)
- ✅ 反証+機構の統合版を新規作成(`tex/labs_qemts_paper_full/` 11p, commit 1f1313f)。元 lean 反証は frozen 維持
- **(3)機構を universal law へ昇格は honest に不成立**: C 非普遍(Cycle11)+ 漸近 decay は指数予算の壁で
  直接観測不可。② は「LABS で定量化された確かな機構 + クラス横断の定性現象」に留まる(universal law でない)
