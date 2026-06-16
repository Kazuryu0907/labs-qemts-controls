# Extraction: arXiv:2511.04553 — MTS / TabuSearch implementation details

**Paper:** "Scaling advantage with quantum-enhanced memetic tabu search for LABS"
**Authors:** Alejandro Gomez Cadavid, Pranav Chandarana, Sebastián V. Romero, Jan Trautmann, Enrique Solano, Taylor Lee Patti, Narendra N. Hegade (Kipu Quantum + NVIDIA)
**Version / date:** v1, submitted 6 November 2025
**Sources fetched:**
- https://arxiv.org/html/2511.04553v1 (HTML)
- https://ar5iv.labs.arxiv.org/html/2511.04553
- https://arxiv.org/abs/2511.04553

> **Fidelity caveat (read first):** WebFetch reconstructs page content through a summarizing model, so even the lines below labeled "verbatim" carry a risk of transcription drift (LaTeX rendering, line numbering, sub/superscripts). The substance was cross-checked across the HTML and ar5iv mirrors and is consistent, but for byte-exact pseudocode you should still diff against the actual HTML/PDF before locking down a re-implementation. Items not recoverable from any fetch are marked **UNRESOLVED**.

---

## A. Appendix F pseudocode (MTS / TabuSearch)

### Algorithm 1 — Quantum-Enhanced Memetic Tabu Search

Source: paper body + Appendix F (reproduced via HTML fetch).

> **Input:** Sequence length N; population size K or initial population from a quantum sub-routine P_Q; recombination probability p_comb; maximum number of generations G_max; mutation rate p_mut; optional target energy E_target
> **Output:** Best sequence s★ found
>
> 1. Initialize;
> 2. Use P_Q as the initial population. Set s★ to the best energy from the P_Q individuals.
> 3. **while** E(s★) > E_target **and** G ≤ G_max **do**
> 4. &emsp;**if** rand(0,1) < p_comb **then**
> 5. &emsp;&emsp;Select two parents p₁, p₂ (tournament);
> 6. &emsp;&emsp;c ← Combine(p₁, p₂);
> 7. &emsp;**else**
> 8. &emsp;&emsp;c ← a random individual from the population;
> 9. &emsp;Mutate(c, p_mut);
> 10. &emsp;c ← TabuSearch(c);
> 11. &emsp;**if** E(c) < E(s★) **then**
> 12. &emsp;&emsp;s★ ← c
> 13. &emsp;Replace a uniformly random individual in the population by c;
> 14. &emsp;G ← G + 1;
> 15. **return** s★

### Algorithm 2 — TabuSearch (Appendix F)

Introductory prose (verbatim, ar5iv):
> "Tabu search is a metaheuristic for combinatorial optimization that extends greedy local search with a short-term memory to avoid cycling and to encourage exploration. Recently visited states are declared tabu for a limited tenure so that the search can traverse non-improving regions without immediately undoing itself; an aspiration criterion lifts tabu status when a move yields a new global best."

Pseudocode (reconstructed via HTML fetch):

> **Input:** starting sequence s₀
> **Output:** locally improved sequence s̃
>
> 1. s̃ ← s₀; p ← s₀
> 2. Initialize TabuList[1:N] ← 0
> 3. M ← random_int(0, N) + ⌊N/2⌋   (range: [N/2, 3N/2])
> 4. **for** t = 1 **to** M **do**
> 5. &emsp;Choose index i★ with minimum energy among {i | TabuList[i] < t}
> 6. &emsp;p ← Flip(p, i★)
> 7. &emsp;θ_min, θ_max ← M/10, M/50
> 8. &emsp;TabuList[i★] ← t + random_int(θ_min, θ_max)
> 9. &emsp;**if** E(p) < E(s̃) **then**
> 10. &emsp;&emsp;s̃ ← p
> 11. **return** s̃

> ⚠️ Note on line 7 (θ): the fetch returned `θ_min, θ_max ← M/10, M/50`. This is **internally inconsistent**, because M/10 > M/50, so the "min/max" labels are swapped relative to the values, and `random_int(θ_min, θ_max)` with min>max is ill-defined. This is almost certainly a transcription artifact of the summarizing fetch (the true paper likely has `M/50, M/10` or different constants). **Treat the exact tenure constants as UNRESOLVED — verify against the PDF.**

### Algorithm 3 — Combine and Mutate (Appendix F)

> **Combine(p₁, p₂):**
> - Choose cut point k ∈ {1,…,N−1} uniformly
> - **return** p₁[1:k] ∥ p₂[k+1:N]
>
> **Mutate(s, p_mut):**
> - **for** i = 1 **to** N **do**
> - &emsp;**if** rand(0,1) < p_mut **then**
> - &emsp;&emsp;s ← Flip(s, i)
> - **return** s

Caption prose (ar5iv): "Combine and Mutate operators generate starting points for the local improver." Combine is described as "single-point crossover by selecting a random cut point and concatenating parent segments."

---

## B. Population update rule (MOST IMPORTANT)

- **Who is replaced:** Algorithm 1 line 13 — *"Replace a uniformly random individual in the population by c"* (HTML fetch). The offspring c replaces a **uniformly random** population member, NOT the worst, NOT a parent.
- **Conditional vs unconditional:** The replacement on line 13 is **unconditional** — it sits after the `if E(c) < E(s★)` block (lines 11–12) and is executed every generation regardless of c's quality. The conditional check only updates the global-best tracker s★, not the population.
- **Steady-state vs generational:** **Steady-state.** One offspring is produced and inserted per generation (one `while` iteration = one individual replaced). No generational replacement of the whole population.
- **Elitism:** The population itself is **not** elitist (a random member, possibly better than c, can be overwritten by a worse c). The only elitism is the external incumbent s★ (lines 11–12), which is never lost. So: elitist in the *reported best*, non-elitist in the *population pool*.
- **Restart / diversity maintenance on convergence:** **No restart or re-initialization mechanism appears in Algorithm 1.** There is no detected-convergence trigger, no diversity injection, no population re-seeding. The only stopping/looping controls are `E(s★) ≤ E_target` and `G ≤ G_max`. Diversity comes solely from the `rand(0,1) ≥ p_comb` branch (line 7–8, pick a random individual instead of crossover) and from Mutate. **No explicit diversity-preservation/restart clause → recorded as UNRESOLVED only in the sense that absence is confirmed; i.e., the paper contains no such mechanism.**

Source: Algorithm 1, body + Appendix F.

---

## C. TabuSearch details

- **Number of steps M:** `M ← random_int(0, N) + ⌊N/2⌋`, stated range **[N/2, 3N/2]** (Algorithm 2 line 3). M is re-drawn on every TabuSearch call.
- **Tabu tenure formula:** `θ_min, θ_max ← M/10, M/50`; update `TabuList[i★] ← t + random_int(θ_min, θ_max)` (lines 7–8). **The θ_min/θ_max ordering is inconsistent as fetched (see warning in §A) → exact constants UNRESOLVED.**
- **Aspiration criterion:** Described in prose ("an aspiration criterion lifts tabu status when a move yields a new global best") but **NOT visible as an explicit line in the fetched Algorithm 2 pseudocode** (the fetch reported it as "implicit"). The exact aspiration implementation (whether tabu status is overridden when a flip would beat s̃/global best) is **UNRESOLVED** — prose asserts it exists, pseudocode line not recovered.
- **Neighborhood:** Single-bit-flip (1-flip) neighborhood. Move = `Flip(p, i★)`, choosing the single index of minimum energy among non-tabu indices (line 5). Best-improvement selection over the admissible (non-tabu) 1-flip neighborhood.
- **Initial tabu list state:** `TabuList[1:N] ← 0` (line 2) — all entries initialized to 0 (no index tabu at start). Admissibility test is `TabuList[i] < t`.

---

## D. Evaluation-counting convention (PRIORITY)

- **TTS unit:** *"The time-to-solution (TTS) is measured the number of objective evaluations until the known optimal is for the first time."* (verbatim, multiple fetches; note the sentence itself appears slightly garbled in the source rendering — "is found for the first time" implied).
- **Runtime conversion:** "TTS × τ" gives runtime, where τ is "the time to make one function evaluation."
- **Single-thread rule (verbatim, ar5iv):** *"We run the MTS with a single thread to avoid over-estimation of the number of objective evaluations, and we stop the program as soon as the certified optimum is found."*
- **N-per-step vs 1-per-step:** **UNRESOLVED.** No fetched text states whether evaluating the full N-flip neighborhood in one tabu step counts as N objective evaluations or 1. The fetches explicitly confirm the paper "does not clarify whether evaluating all N single-flip neighbors in each tabu search iteration counts as N separate evaluations or as a batch operation."
- **"sweep" definition:** **UNRESOLVED / not present.** The word "sweep" was not found in any fetch.
- **Incremental / delta-energy computation:** **UNRESOLVED / not present.** No sentence about Δ-energy or incremental LABS-energy update was recovered near Algorithm 2 or in methods.
- **Single-thread equivalent method:** Only the qualitative statement above ("single thread to avoid over-estimation"); no explicit formula for single-thread conversion. **UNRESOLVED (beyond that sentence).**

---

## E. TTS statistical definition

- **Replicate / seed structure (verbatim-ish):** "27 ≤ N ≤ 37, m ∈ {MTS, QE-MTS}, r ≤ 100 and s ≤ 100" — i.e., up to 100 replicates r, each with up to 100 seeds s, per (N, method).
- **Per-replicate summary:** `Ỹ(N, m, r) = median{ Y(N, m, r, s) }` (median over the s seeds within a replicate).
- **Quantiles:** p ∈ **{0.10, 0.50, 0.90}** (NOT 0.05/0.95). `Q₀.₅₀(N, m)` is the "median of medians."
- **Median-of-medians:** Inner median over seeds (→ Ỹ per replicate), then quantiles taken over replicates; Q₀.₅₀ = median of the per-replicate medians.
- **Bootstrap:** "two-stage bootstrap ... with B = 5000" draws; "resample replicates with replacement within each (N, m)"; reports "95% confidence intervals for κ and R²."
  - ⚠️ One fetch reported "B = 5000," another said "B = 5000 draws" — consistent. (An earlier fetch once said 5000; treat B=5000 as the value, but verify.)
- **Functional form of fit:** `Qₚ(N, m) ∼ (κ_{m,p})^N`.

---

## F. MTS (random-seed baseline) absolute TTS values + κ=1.37 fit (PRIORITY)

- **κ fit (Table 1, verbatim CIs):**

  | Method | Summary | κ 95% CI | R² 95% CI |
  |--------|---------|----------|-----------|
  | MTS    | Q₀.₅₀   | [1.36, 1.37] | [0.85, 0.87] |
  | MTS    | Q₀.₁₀   | [1.34, 1.36] | [0.85, 0.88] |
  | MTS    | Q₀.₉₀   | [1.37, 1.39] | [0.85, 0.87] |
  | QE-MTS | Q₀.₅₀   | [1.23, 1.25] | [0.86, 0.89] |
  | QE-MTS | Q₀.₁₀   | [1.25, 1.27] | [0.83, 0.91] |
  | QE-MTS | Q₀.₉₀   | [1.24, 1.25] | [0.90, 0.92] |

  Abstract phrasing: MTS scales as **O(1.34^N)** (quoted as "best-known classical heuristic"), QE-MTS as **O(1.24^N)**; QAOA reference O(1.46^N); projected crossover at **N ≳ 47**. (The "1.37" of the question corresponds to the MTS Q₀.₅₀ upper CI; the headline classical number quoted in the abstract is 1.34.)

- **Prefactor of the fit:** **UNRESOLVED.** The fit is reported as a pure exponential `∼ κ^N`; no multiplicative prefactor / constant term was recovered from text or Table 1.

- **Absolute MTS TTS at N=27 and N=37 (figure read — LOW CONFIDENCE):** No numerical table of absolute TTS values exists in the paper for individual N. From a Figure 2 log-axis reading (approximate, via fetch):
  - N=27: MTS median TTS ≈ **10³–10⁴**
  - N=37: MTS median TTS ≈ **10⁵–10⁶**
  - Sanity check against κ=1.34–1.37: 1.34^(37−27) = 1.34^10 ≈ 1.9×10², i.e. ~2 orders of magnitude growth over the range, consistent with a 10³–10⁴ → 10⁵–10⁶ rise. So the **order of magnitude is ~10³ at N=27 and ~10⁵–10⁶ at N=37**, but the exact figure values are **partially UNRESOLVED** (read from a log axis via fetch, not a table).

---

## G. QE seed injection method

- **Verbatim (HTML fetch):** *"DCQO is run for a finite number of shots and the lowest bitstring is replicated K times to form the initial population."*
- **Interpretation:** The **single best (lowest-energy) bitstring** from the DCQO shots is **replicated K=100 times** to form P_Q. It is **NOT** the top-100 distinct bitstrings.
- **Shots count (10⁵):** The "best-of-10⁵-shots" framing in the question was **not explicitly confirmed** as 10⁵ in the fetched text — only "a finite number of shots" was recovered. **Exact shot count UNRESOLVED.**
- **Mutation after replication:** **UNRESOLVED.** No fetched text states whether mutation/perturbation is applied to the K replicated copies at injection time. (Note: in Algorithm 1, mutation only occurs inside the generational loop on offspring c, line 9; the initial population P_Q is set directly on line 2 with no mutation step shown. This suggests the K copies are seeded identically and diversified only later via the loop — but the paper does not state this explicitly for the injection step.)

---

## H. Parameter provenance (p_comb=0.9, p_mut=1/N, tournament=2, K=100)

- **Location:** Main text, **Section III.2** (per fetch).
- **Verbatim:** *"In both MTS and QE-MTS, we use K=100, p_comb=0.9, p_mut=1/N and tournament size 2."*
- **Value check:** All four match the question's values (p_comb=0.9 ✓, p_mut=1/N ✓, tournament=2 ✓, K=100 ✓).
- ⚠️ The exact section label "III.2" came from the summarizing fetch and should be verified; the values themselves are corroborated.

---

## UNRESOLVED SUMMARY

1. **(A/C) Exact θ_min/θ_max tenure constants** — fetched as `M/10, M/50` but min>max is inconsistent; true constants/ordering must be read from the PDF.
2. **(C) Aspiration criterion as an explicit pseudocode line** — asserted in prose, not recovered as a code line in Algorithm 2.
3. **(D) N-per-step vs 1-per-step evaluation counting** — paper does not clarify; not recoverable.
4. **(D) "sweep" definition** — not present / not found.
5. **(D) Δ-energy / incremental energy update** — not present / not found.
6. **(D) Single-thread equivalence formula** — only the qualitative "single thread to avoid over-estimation" sentence; no formula.
7. **(F) Fit prefactor** — none recovered; fit reported as pure κ^N.
8. **(F) Exact absolute MTS TTS at N=27/37** — only a low-confidence log-axis figure read (~10³ and ~10⁵–10⁶); no numeric table.
9. **(G) Exact DCQO shot count** — "finite number of shots" only; the "10⁵" was not confirmed.
10. **(G) Mutation applied to the K replicated seeds at injection** — not stated.
11. **(B/A) Byte-exact pseudocode** — all "verbatim" blocks are fetch-reconstructed; not guaranteed byte-exact vs the PDF.
12. **(H) Section number "III.2"** — from fetch; verify label.
