# LABS DCQO シード生成 仕様(逐語抽出)

出典: A. Gomez Cavadid et al., *"Scaling advantage with quantum-enhanced memetic tabu search for LABS"*,
arXiv:2511.04553v1 (2025年11月7日). PDF: `papers/labs_qemts/2511.04553_qemts.pdf` (9 ページ).

本書は DCQO (digitized counterdiabatic quantum optimization) によるシード生成を **statevector シミュレータで数値再現できる粒度** で仕様化する。
論文で明示されていない箇所は **UNRESOLVED** と明記する。曖昧箇所は両解釈を併記する。

注意: 論文は arXiv abstract と本文で著者名表記が "Gomez Cavadid"/"Gomez Cavadi" など揺れあり。実装には無関係。

---

## 0. 全体の流れ(概観)

1. 問題 Hamiltonian `H_f`(LABS の 2 体 + 4 体 Ising)を構成する(§1)。
2. 初期 Hamiltonian `H_i = Σ_j h_x^j σ_x^j`, `h_x^j = -1`、初期状態 `|+>^⊗N`(§2)。
3. counterdiabatic ドライバ `A_λ ≈ λ̇ α_1(λ) O_1`(`l=1` nested commutator, §3)。係数 `α_1(λ)` は action 最小化(§3.3)。
4. **impulse regime**: 断熱項 `H_ad` を落とし、CD 項のみで時間発展(§4)。
5. デジタル化: Trotter-Suzuki 1 次分解 → 2 量子ビット/4 量子ビット回転ゲート列(§5)。
6. 状態を `n_shots = 10^5` 回測定し、各ビット列のエネルギー `E(s)` を評価、最低エネルギーのビット列群をシードとする(§6)。

---

## 1. 問題 Hamiltonian H_f(LABS エネルギーのスピン表現)

### 1.1 古典コスト関数(Eq.1, p.2)
LABS 系列 `s = (s_1,…,s_N) ∈ {±1}^N` に対し、
```
E(s) = Σ_{k=1}^{N-1} C_k^2,    C_k = Σ_{i=1}^{N-k} s_i s_{i+k}
```
`C_k` は k 番目の自己相関係数。

### 1.2 Ising Hamiltonian(Eq.2, p.2) — **実装の正本**
`s_i ↦ σ_i^z` 写像で得られる long-range Ising:
```
H_f = 2 Σ_{i=1}^{N-2} σ_i^z Σ_{k=1}^{⌊(N-i)/2⌋} σ_{i+k}^z
    + 4 Σ_{i=1}^{N-3} σ_i^z Σ_{t=1}^{⌊(N-i-1)/2⌋} Σ_{k=t+1}^{N-i-t} σ_{i+t}^z σ_{i+k}^z σ_{i+k+t}^z
```
- 2 体項と 4 体項を含む(higher-order Ising / HUBO)。
- 添字は **1-origin**。実装で 0-origin にする際は全添字を −1 すること。
- 定数項(対角シフト)は Eq.2 では落とされている。シードのエネルギー *順序* のみ必要なので定数項は不要。ただし `E(s)` を Eq.1 で直接評価するなら定数込みの真の値が得られる(§6 推奨はビット列を Eq.1 に代入する方式)。

逐語(p.2): "which includes both two- and four-body interactions, characteristic of higher-order spin-glass models."

### 1.3 項数(Eq.3, Eq.4, p.2)— 検算用
```
n_two(N)  = (N/2)(N/2 − 1)            (N 偶数)
          = ((N−1)/2)^2               (N 奇数)
n_four(N) = (N/12)(N/2 − 1)(2N − 5)   (N 偶数)
          = (1/24)(N−3)(N−1)(2N−1)    (N 奇数)
```
(注: テキスト抽出 L143 では four 係数の符号が崩れているが、PDF 画像 p.2 Eq.4 を正本とする。)

### 1.4 対称性(p.2)
- global bit-flip: `(s_1,…,s_N) ≡ (−s_1,…,−s_N)`
- bit-reversal: `(s_1,…,s_N) ≡ (s_N,…,s_1)`
- 探索空間を `2^N → 2^{N-2}` に縮約可。**本研究ではスケーリング指数を測るため symmetry-based reduction は適用していない**(p.2: "we do not apply symmetry-based instance reduction")。

---

## 2. 初期 Hamiltonian H_i と初期状態(p.3)

```
H_i = Σ_j h_x^j σ_x^j,    h_x^j = -1  (全 j)
```
基底状態は `|ψ(0)⟩ = |+⟩^⊗N`(`σ_x |+⟩ = +|+⟩`)。
逐語(p.3): "we set `h_j^x = −1` so that the ground state of `H_i` is `|ψ(0)⟩ = |+⟩^⊗N` with `σ^x|±⟩ = ±|±⟩`."

断熱経路: `H_ad(λ) = (1 − λ) H_i + λ H_f`(p.3)。`λ(t)` は `0 → 1` を toggle。

---

## 3. Counterdiabatic 項(l=1 nested commutator)

### 3.1 一般式(Eq.6, p.3)
nested-commutator 級数(Claeys 2019, ref.26)による近似 gauge potential:
```
A_λ^(l) = i Σ_{k=1}^{l} α_k(λ) O_{2k-1}(λ)
O_0(λ) = ∂_λ H_ad
O_k(λ) = [H_ad, O_{k-1}(λ)]   (k≥1, 入れ子の交換子)
```
`l→∞` で厳密 gauge potential `A_λ` に収束。本研究は **`l=1`(first-order)のみ** 使用。
発展する全 Hamiltonian: `H(λ) = H_ad(λ) + λ̇ A_λ^(l)`。

### 3.2 O_1 の厳密式(Eq.7, p.3 / Eq.B1, p.6)— **実装の正本**
`l=1` の交換子 `O_1 = [H_ad, ∂_λ H_ad]` を評価した結果(本文 Eq.7 は前半 2 項のみ、Appendix B Eq.B1 が全 6 項の完全形)。

**完全形(Eq.B1, p.6):**
```
−i O_1 = 4 Σ_{i=1}^{N-2} h_i^x σ_i^y Σ_{k=1}^{⌊(N-i)/2⌋} σ_{i+k}^z
       + 4 Σ_{i=1}^{N-2} σ_i^z Σ_{k=1}^{⌊(N-i)/2⌋} h_{i+k}^x σ_{i+k}^y
       + 8 Σ_{i=1}^{N-3} h_i^x σ_i^y Σ_{t=1}^{⌊(N-i-1)/2⌋} Σ_{k=t+1}^{N-i-t} σ_{i+t}^z σ_{i+k}^z σ_{i+k+t}^z
       + 8 Σ_{i=1}^{N-3} σ_i^z Σ_{t=1}^{⌊(N-i-1)/2⌋} Σ_{k=t+1}^{N-i-t} h_{i+t}^x σ_i^z σ_{i+t}^y σ_{i+k}^z σ_{i+k+t}^z
       + 8 Σ_{i=1}^{N-3} σ_i^z Σ_{t=1}^{⌊(N-i-1)/2⌋} Σ_{k=t+1}^{N-i-t} h_{i+k}^x σ_i^z σ_{i+t}^z σ_{i+k}^y σ_{i+k+t}^z
       + 8 Σ_{i=1}^{N-3} σ_i^z Σ_{t=1}^{⌊(N-i-1)/2⌋} Σ_{k=t+1}^{N-i-t} h_{i+k+t}^x σ_i^z σ_{i+t}^z σ_{i+k}^z σ_{i+k+t}^y
```
- 構造: 各 σ_z 文字列の **1 文字を σ_y に置換した項** の総和。係数は 2 体由来が 4、4 体由来が 8。
- `h_*^x = -1`(§2)なので、係数の符号は `h` 因子で反転する(例: `4 h_i^x = -4`)。実装では `h_i^x = -1` を代入して定数化してよい。
- 添字構造は Eq.2(H_f)と完全対応(2 体ブロック ↔ 2 体項、4 体ブロック ↔ 4 体項)。
- 逐語(p.3 Eq.7 前半): `−i O_1 = 4 Σ_{i=1}^{N-2} Σ_{k=1}^{⌊(N-1)/2⌋}? [h_i^x σ_i^y σ_{i+k}^z + h_{i+k}^x σ_{i+k}^y σ_i^z] + 8 Σ ...`
  - **曖昧点 A**: 本文 Eq.7 の 2 体ブロックの内側和の上限は PDF 上 `⌊(N-1)/2⌋` 風に見えるが、Appendix B Eq.B1 では `⌊(N-i)/2⌋`。**Eq.B1(`⌊(N-i)/2⌋`)を採用すること**(H_f Eq.2 と整合)。

### 3.3 係数 α_1(λ) の決定法(action 最小化, Appendix B, p.6)

action `S_l = Tr[G_l^2]`, `G_l = ∂_λ H_ad − i [H_ad, A_λ^(l)]` の最小化(Demirplak-Rice / Claeys)。
`l=1` の解(Appendix B, p.6, 逐語):
```
α_1(λ) = −Γ_1(λ) / Γ_2(λ),    Γ_k(λ) = Tr[ O_k^†(λ) O_k(λ) ]
```

**Γ_1(λ) の閉形式(Eq.B4, p.6)— 実装の正本:**
```
Γ_1(λ) = Σ_{a∈{2,4}} c_a Σ_{A∈G_a} S_x(A),    c_2 = 16, c_4 = 64
S_x(A) = Σ_{p∈A} (h_p^x)^2
```
- `G_2`, `G_4` = Eq.2 に現れる **2 体・4 体相互作用項の集合**(各 `A` は 1 つの相互作用項を構成するキュービット添字集合)。
- `h_p^x = -1` なので `(h_p^x)^2 = 1` → `S_x(A) = |A|`(= 2 体項なら 2、4 体項なら 4)。
- したがって(`h_x≡-1` 代入時): `Γ_1 = 16·2·n_two(N) + 64·4·n_four(N) = 32 n_two + 256 n_four`。**λ 非依存の定数**。

**Γ_2(λ) の閉形式(Eq.B5, p.6):**
```
Γ_2(λ) = −256 [ 64 λ^2 I_{44}
              + Σ_{A∈G_2} ( λ^2 S_x(A) + (1−λ)^2 ( S_{bx}(A) + 4 P_x(A) − S_x(A)^2 ) )
              + 4 Σ_{A∈G_4} ( 4 λ^2 S_x(A) + (1−λ)^2 ( S_{bx}(A) + 4 P_x(A) − S_x(A)^2 ) ) + 4 λ^2 (4 I_{24} + I_{22}) ]
```
補助量の定義(Eq.B5 直後, p.6):
```
S_{bx}(A) = Σ_{p∈A} (h_p^x h_p^b)^2     ← 下記 曖昧点 B 参照
P_x(A)    = Σ_{p<q∈A} (h_p^x h_q^x)^2
I_{αβ}(a,b) = { a_p | a_p = b_q, ∀(p,q) ∈ [1,α]×[1,β] }
              a := (a_0,…,a_α) ∈ G_α,  b := (b_0,…,b_β) ∈ G_β,  α,β ∈ {2,4}
```
- `I_{αβ}` は 2 つの相互作用項 `a∈G_α`, `b∈G_β` が **共有するキュービット添字の集合**(交差を数える指標)。`I_{44}`, `I_{24}`, `I_{22}` はそれぞれ {4体,4体},{2体,4体},{2体,2体} の項ペア間の overlap カウント。
- `Γ_2(λ)` は `λ` の 2 次多項式(`λ^2` と `(1−λ)^2` の項)。`α_1(λ) = −Γ_1/Γ_2` は λ の有理関数(分子定数 / 分母 2 次)。
- **曖昧点 B**: `S_{bx}` の `h_p^b` は **bias field**(ref.10-12 の bias-field DCQO 由来)と思われるが、本論文では bias を導入していない記述が見当たらない。本研究設定では bias なし → `h_p^b = 0` または項自体が無効化される解釈が自然だが、論文は明示しない。**両解釈**:
  - (B-1) bias なし → `h_p^b = 0` → `S_{bx}(A) = 0`。Γ_2 の `(1−λ)^2` 括弧は `4 P_x(A) − S_x(A)^2` に簡約。
  - (B-2) `h^b` を別の意味(例: `h^z`)とする → 不明。
  - → **UNRESOLVED-1**: `h_p^b` の定義が本文中に無い。実装では (B-1) を既定とし、numerical に α_1(λ) を交換子の直接トレース計算(下記)で検証することを推奨。

**トレースの実評価法(数値再現で安全な代替):**
論文は閉形式 Eq.B4/B5 を「cubic スケーリングのトレースを解析的に効率化したもの」と述べる(p.6: "the numerical computation … can become computationally expensive … we describe how it was analytically computed")。実装者は次のいずれでもよい:
- (i) 小 N では `O_1` を疎行列で陽に構成し `Γ_1 = Tr[O_1^† O_1]`, `Γ_2 = Tr[O_2^† O_2]`(`O_2 = [H_ad, O_1]`)を直接計算 → `α_1(λ) = −Γ_1/Γ_2`。Pauli 文字列のトレースは `Tr[P]=0`(非恒等)/`2^N`(恒等)で評価。
- (ii) 大 N では Eq.B4/B5 の閉形式を使う(ただし曖昧点 B の解決が必要)。
- **両者は一致するはず**(論文の主張)。実装時は小 N で (i)↔(ii) を突合せること。

---

## 4. スケジュール λ(t) と impulse regime

### 4.1 λ(t) の関数形 — **UNRESOLVED-2(重大)**
- 本文(p.3): "`λ(t)` toggles adiabatically the system, starting from … `H_i` … towards `H_f`"。`λ: 0→1`。境界 `λ(0)=0, λ(T)=1` のみ明示。
- **関数形(sin^2 等)は本論文に一切記載されていない。** タスク指示の "sin^2 等" は仮説であり、本 PDF では確認できなかった。
- 関連先行研究(同グループ; ref.15 Cavadid 2024 PRApplied "Efficient DCQO within impulse regime for portfolio optimization", ref.11-13)では `λ(t) = sin^2( (π/2) sin^2(π t / 2T) )` 型がよく使われるが、**本論文での採用は未確認**。実装では先行研究の慣用形を仮置きしつつ UNRESOLVED と明記すること。
- 注: impulse regime では `α_1(λ) λ̇` のみが効くため、ゲート角は `λ̇(t)` を通じて λ(t) の形に依存する(§5)。

### 4.2 総時間 T — **UNRESOLVED-3**
- `Δt = T/n_trot`(p.3)とあるが `T` の具体値は記載なし。
- 後述の通り `n_trot → ∞` の連続極限を取るため、最終的に有限ゲート列に落とすには別途離散化が必要(§5 曖昧点 D)。

### 4.3 impulse regime(p.3, L254 周辺)— 逐語
"For a fast evolution, the adiabatic contribution `H_ad(λ)` becomes negligible compared to `H_cd(λ)` and therefore, can be omitted. This is known as the **impulse regime** … it reduces the number of resources needed without compromising performance."
→ **発展演算子から `H_ad` を完全に落とし、CD ドライバ `λ̇ α_1(λ) O_1` のみで時間発展する。**

連続発展演算子(p.3, L182):
```
U(T,0) = Π_{k=1}^{n_trot} exp[ Δt · α_1(kΔt) · λ̇(kΔt) · O_1(kΔt) ],   Δt = T/n_trot
```
本研究は **`n_trot → ∞` の連続極限**(p.3: "we take the limit `n_trot → ∞` to get the continuous time-evolution operator under `H(λ)` in the impulse regime")。

---

## 5. デジタル化(Trotter 段数とゲート)

### 5.1 Trotter 分解
1 次 Trotter-Suzuki(p.3, p.6 Eq.B2)。回転角の定義(Appendix B, p.6, L431 周辺):
```
U(T,0) = Π_{k=1}^{n_trot} exp[ θ(kΔt) O_1(kΔt) ],   θ(t) := Δt · α_1(t) · λ̇(t)
```
逐語(p.6): "The DCQO circuit is given by `U(T,0) = Π_{k=1}^{n_trot} exp[θ(kΔt) O_1(kΔt)]`, where `θ(t) = Δt α_1(t) λ̇(t)`."

- **曖昧点 C(回転角)**: タスク指示の "θ = 2 λ̇ α_1 Δt × 係数?" について — 基本角は `θ = Δt α_1 λ̇`。各 Pauli 文字列ゲートの回転角は **Eq.B2/B3 の各 exp 内係数**(下記)が乗る。すなわちゲート角 = `(B1 の項係数) × θ`。例:
  - 2 体ブロック: `exp[4 i θ(kΔt) h_i^x σ_i^y σ_{i+k}^z]` → `R_{Y,Z}(4 θ h_i^x)`(後述 R 定義)。
  - 4 体ブロック: `exp[8 i θ(kΔt) h_i^x σ_i^y σ_{i+t}^z σ_{i+k}^z σ_{i+k+t}^z]` → `R_{Y,Z,Z,Z}(8 θ h_i^x)`。
  - 係数 4/8 は Eq.B1 の項係数そのもの。`h^x=-1` で符号反転。

### 5.2 Eq.B2(Trotter 化後の演算子, p.6)— 各 exp の逐語
```
U(T,0) = Π_{k=1}^{n_trot} (
   Π_{i=1}^{N-2} Π_{k'=1}^{⌊(N-i)/2⌋}  exp[4 i θ(kΔt) h_i^x σ_i^y σ_{i+k'}^z] · exp[4 i θ(kΔt) h_{i+k'}^x σ_i^z σ_{i+k'}^y]
 ) × (
   Π_{i=1}^{N-3} Π_{t=1}^{⌊(N-i-1)/2⌋} Π_{k'=t+1}^{N-i-t}
     exp[8 i θ h_i^x σ_i^y σ_{i+t}^z σ_{i+k'}^z σ_{i+k'+t}^z] · exp[8 i θ h_{i+t}^x σ_i^z σ_{i+t}^y σ_{i+k'}^z σ_{i+k'+t}^z]
   · exp[8 i θ h_{i+k'}^x σ_i^z σ_{i+t}^z σ_{i+k'}^y σ_{i+k'+t}^z] · exp[8 i θ h_{i+k'+t}^x σ_i^z σ_{i+t}^z σ_{i+k'}^z σ_{i+k'+t}^y]
 )
)
```
(内側の和添字を `k'` と書いて外側 Trotter 添字 `k` と区別した。PDF は両方 `k` で記載。)

### 5.3 一般化 Pauli 回転の定義(Eq.B3, p.6)
```
R_P(x) := exp(−i x P)
```
これを使った回路形(Eq.B3, p.6):
- 2 体ブロック(各 (i,k') について):
  `R_{Y,Z_{i+k}}(4 θ h_i^x) · R_{Z, Y_{i+k}}(4 θ h_{i+k}^x)`
  逐語: `R_{Y,Z_{i+k}}(4θ(kΔt) h_i^x) R_{Z,Y_{i+k}}(4θ(kΔt) h_{i+k}^x)`
- 4 体ブロック(各 (i,t,k') について、4 ゲート):
  `R_{Y,Z,Z,Z}(8θ h_i^x) · R_{Z,Y,Z,Z}(8θ h_{i+t}^x) · R_{Z,Z,Y,Z}(8θ h_{i+k}^x) · R_{Z,Z,Z,Y}(8θ h_{i+k+t}^x)`

**重要(符号)**: `R_P(x)=exp(−ix P)` と Eq.B2 の `exp[+ i (係数·θ) P]` を一致させるには、回転角 `x = −(係数·θ·h^x)`。論文は Eq.B3 で角を `4θ h_i^x` 等とそのまま書いているので、**符号規約は `R_P(x)=exp(−ixP)` 定義下で `x = 係数·θ·h^x` の符号を含む**。実装では `exp[+i·(係数·θ·h^x)·P]` を直接適用するのが最も曖昧さがない(Eq.B2 が正本)。

### 5.4 ハードウェアゲート分解(Fig.3, Fig.4, p.7)
- **Fig.3(2 量子ビットブロック)**: `R_{YZ}(θ) R_{ZY}(θ)` を **2 個の entangling `R_{ZZ}` ゲート + 4 個の単一量子ビット回転** で実装。
  逐語キャプション(p.7): "Decomposition of the block of two-qubit rotations `R_{YZ}(θ)R_{ZY}(θ)`, requiring 2 entangling gates `R_{ZZ}` and 4 single-qubit gates."
  - 図中の単一量子ビット回転は `R_X(±π/2)` 型のバシス変換(Y↔Z 基底変換)+ 2 つの `R_{ZZ}(θ)`。
- **Fig.4(4 量子ビットブロック)**: `R_{YZZZ}(θ) R_{ZYZZ}(θ) R_{ZZYZ}(θ) R_{ZZZY}(θ)` を **10 個の entangling `R_{ZZ}` + 28 個の単一量子ビット回転** で実装。
  逐語キャプション(p.7): "…requiring 10 entangling gates `R_{ZZ}` and 28 single-qubit gates."
  - 図中に `R_X(±π/2)`, `R_X(π)`, `R_Z(θ)` 等が現れる。**個々のゲート配置は Fig.4 の図でのみ与えられ、本文に数式列はない**。statevector シミュレータでは分解せず `exp[i·係数·θ·(4体Pauli文字列)]` を直接 4-qubit ユニタリとして適用すれば等価(分解は実機ゲート数見積り用)。

### 5.5 ゲート数(p.6, L505-507)— 逐語
- 2 体ブロック: `R_{ZZ}` 2 個 + 単一量子ビット 4 個。
- 4 体ブロック: `R_{ZZ}` 10 個 + 単一量子ビット 28 個。
- "the number of entangling gates to do a single trotter step of DCQO is equivalent to doing two layers of QAOA."
- 文脈数値: `N=67` で QAOA(p=12)は 140 万 entangling gates、DCQO は 23.63 万(236.3 thousand)。

### 5.6 曖昧点 D(Trotter 段数の実値)— **UNRESOLVED-4**
- 本文は `n_trot → ∞`(連続極限)を取るとあり(§4.3)、**有限の `n_trot` 値も `Δt` も `T` も具体的に与えられていない**。
- statevector シミュレーションで連続極限を再現するには:
  - (D-1) `n_trot` を十分大きく取り収束させる、または
  - (D-2) impulse regime で `H_ad` を落とした単一演算子 `exp[ (∫_0^T α_1(λ(t)) λ̇(t) dt) O_1 ]`(O_1 が λ に陽依存しないなら積分可)を 1 ステップで適用。
- **O_1 自体は λ 非依存**(σ 構造のみ、係数 `h^x` は定数)。λ 依存はスカラー `α_1(λ)λ̇` のみ。よって全発展は
  `U = exp[ Θ_tot · O_1 ]`, `Θ_tot = ∫_0^T α_1(λ(t)) λ̇(t) dt = ∫_0^1 α_1(λ) dλ`(変数変換 `dt λ̇ = dλ`)。
  → **連続極限では単一スカラー `Θ_tot = ∫_0^1 α_1(λ) dλ` だけが効く。** これは λ(t) の関数形に依存しない(端点 0→1 のみで決まる)積分。
  - これにより UNRESOLVED-2(λ(t) 形)と UNRESOLVED-3(T)は **連続極限では結果に影響しない**ことが導かれる(impulse regime + l=1 の帰結)。Trotter 化(有限 n_trot)では各ステップ角 `θ(kΔt)` が λ(t) に依存するが、`n_trot→∞` で積分に収束。
  - ただし O_1 は非可換項の和なので、有限 Trotter では Trotter 誤差が残る。連続極限・単一 `exp[Θ_tot O_1]` は 1 次 Trotter の `n_trot→∞` 極限と厳密一致するわけではない(O_1 内部の非可換性)。**論文の "continuous time-evolution operator under H(λ)" がどちらを指すか曖昧** → 実装では Eq.B2 の積形(各 Pauli を順次 exp)を `n_trot` 大で適用するのが論文 Fig.3/4 のゲート構成と整合。

---

## 6. サンプリング(p.3, p.4)

- 各回路実行後、全キュービットを `n_shots = 10^5` 回測定し、ビット列 `b_0…b_{N-1}` (`b_i ∈ {0,1}`)を得る(p.3)。
- 各 measurement を `H_f` のエネルギーに対応付ける(p.3: "Each measurement translates into an energy sample of `H_f`")。`b_i ∈ {0,1} ↦ s_i = 1 − 2 b_i` ∈ {±1}(σ_z 固有値; **写像方向は両解釈あり** — `s_i = (−1)^{b_i}` でも可、bit-flip 対称性で結果同値)。エネルギーは Eq.1 で評価推奨。
- **best bitstring 選択基準**: 最低エネルギー。QE-MTS では DCQO の最低エネルギービット列を `K=100` 個複製して初期 population とする(p.3, Algorithm 1):
  逐語(p.3): "the lowest bitstring is replicated K times to form the initial population." (`K = 100`, `p_comb = 0.9`, `p_mut = 1/N`, tournament size 2.)
- Appendix D の alternative QE-MTS(Fig.6)では **複数 DCQO run の最低エネルギービット列群** で population を構成(単一複製ではなく多様な best seeds)。これがより頑健で MTS best seeds を 1-2 桁上回る(p.8)。

**シミュレーションの実務**: statevector を得たら、各基底状態 `|x⟩` の確率 `|⟨x|ψ⟩|^2` から `n_shots=10^5` 個サンプリング(or 全分布から argmin E を直接取得)。シードは argmin E のビット列。

---

## 7. シード品質に関する数値

- **本論文には DCQO シード単体の merit factor / 近似比 / エネルギー分布の具体数値・ヒストグラムは掲載されていない。**(Fig.6 はシードではなく QE-MTS 全体の TTS 比較。)
- 間接的記述(p.8, Appendix D): alternative QE-MTS の best DCQO seeds は "outperform the best MTS seeds by up to two orders of magnitude"(TTS で)。ただし N=33,35,37 では改善なし。
- Fig.1(p.2)は LABS vs spin-glass の 1-flip local minima 密度 `f_LO`(シード品質ではなく landscape ruggedness の図)。
- → **UNRESOLVED-5**: DCQO シードの merit factor / approximation ratio / エネルギー分布の数値は本 PDF に無い。

---

## 8. 計算資源(Table II, p.8 / Fig.7 / L403)

### 8.1 EC2 インスタンスと GPU(Table II, p.8)— 逐語
| Instance | GPUs | vCPUs | RAM | GPU memory | Max N |
|---|---|---|---|---|---|
| A100 (`AWS p4d.24xlarge`)   | 8 | 96  | 1 TB | 320 GB  | 35 |
| H200 (`p5en.48xlarge`)      | 8 | 192 | 2 TB | 1128 GB | 37 |
| B200 (`P6-b200.48xlarge`)   | 8 | 192 | 2 TB | 1440 GB | 37 |

- 本文 §3(p.3)では DCQO シミュレーションを **`Amazon EC2 P6-b200.48xlarge`(=B200)**, `27 ≤ N ≤ 37`, `n_shots = 10^5` で実行(Appendix E 参照)。
- B200/H200 の高メモリで `N=37` が可能(A100 は `N≤35`)。
- カーネル: **CUDA-Q(ref.30)** で DCQO 回路を GPU 実行(p.3, p.8 Fig.7)。
- Fig.7(p.8): A100/H200/B200 の DCQO 回路シミュレーション runtime 比較(`N=30..37`、約 10 s〜10^3 s、log スケール)。B200 が最速。**具体 runtime 数値は図のみ**(表なし)。

### 8.2 シード生成時間 T_Q(p.4, L403)— 逐語
```
T_Q = τ_Q × n_shots
```
逐語(p.4): "`T_Q = τ_Q × n_shots`, with `τ_Q` the effective wall-clock time to do one shot."
- これは TTS を実時間に換算する文脈の定義(`TTS = T_Q + T_C`, `T_C = τ_C × #objective-evaluations`)。
- **`τ_Q` の具体値は本文に記載なし** → `T_Q` の数値も不明(`n_shots=10^5` のみ確定)。Fig.7 が `τ_Q × n_trot × …` 相当の wall-clock を図示するが per-shot `τ_Q` は数値化されていない。
- → **UNRESOLVED-6**: `τ_Q`(per-shot 実時間)の数値が無く `T_Q` を算出できない。

---

## 付録: UNRESOLVED 一覧

1. **UNRESOLVED-1**: Γ_2(Eq.B5)中の `h_p^b`(`S_{bx}` の bias field)の定義が本文に無い。本研究が bias を使うか不明(両解釈 B-1/B-2)。
2. **UNRESOLVED-2**: スケジュール `λ(t)` の関数形(sin^2 等)が一切未記載。境界 `λ(0)=0,λ(1)=1` のみ。(ただし §5.6 の連続極限考察により、impulse+l=1 では結果は λ(t) 形に不感の可能性が高い。)
3. **UNRESOLVED-3**: 総時間 `T`(および `Δt`)の具体値が無い。
4. **UNRESOLVED-4**: 有限 Trotter 段数 `n_trot` の実値が無い(`n_trot→∞` の連続極限のみ宣言)。
5. **UNRESOLVED-5**: DCQO シードの merit factor / 近似比 / エネルギー分布の数値が無い。
6. **UNRESOLVED-6**: per-shot 実時間 `τ_Q`(→ `T_Q`)の数値が無い。

---

## 実装チェックリスト(このファイルだけで statevector シム可能か)

- [x] H_f(Eq.2)構成可 — 完全
- [x] H_i, |+⟩^⊗N — 完全
- [x] O_1(Eq.B1)構成可 — 完全(曖昧点 A は Eq.B1 上限を採用で解決)
- [△] α_1(λ): 小 N は交換子直接トレースで計算可(完全)。大 N の閉形式 Eq.B4/B5 は UNRESOLVED-1(h^b)で部分的
- [△] λ(t)/T/n_trot: UNRESOLVED 2-4。**回避策**: 連続極限で `Θ_tot=∫_0^1 α_1(λ)dλ` の単一スカラーに帰着(§5.6)。λ(t) 形に不感の理論的根拠あり。実装は `U=exp[Θ_tot·O_1]` を Trotter 積形(Eq.B2)で近似実装
- [x] ゲート角(Eq.B2/B3)— 完全(`exp[+i·係数·θ·P]` を正本に)
- [x] サンプリング/best 選択 — 完全(n_shots=10^5, argmin E)
- [x] 計算資源 — Table II 完全、T_Q 算出は UNRESOLVED-6

**最小実装方針(推奨)**: ①H_f, O_1 を疎行列/Pauli リストで構成 → ②小 N で α_1(λ) を直接トレースで計算 → ③`Θ_tot=∫_0^1 α_1(λ)dλ` を数値積分 → ④`exp[Θ_tot O_1]|+⟩^⊗N` を Eq.B2 の Trotter 積で適用(n_trot 大)→ ⑤確率分布から argmin E ビット列をシードに。これで UNRESOLVED 2-4 を理論的に回避して再現可能。
