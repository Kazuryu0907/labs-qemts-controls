# labs-qemts-controls

Reproduction code and data for the refutation of the quantum-enhanced memetic tabu
search (QE-MTS) scaling-advantage claim on LABS (arXiv:2511.04553, Kipu+NVIDIA).

**Paper:** *Population diversity, not quantum seeding: ...* (Kazuma Tago, Osaka
Metropolitan University). arXiv: `TODO-on-submission`.

## What this is
A spec-faithful classical reimplementation of the DCQO seed sampler plus a
seed-control ablation showing that the reported TTS exponent compression is a
finite-size population-diversity-collapse artifact, not a property of the quantum
seeds.

## Layout
- `labs/` — implementation: LABS objective + certified optima (`labs_core`,
  `labs_optima`), memetic tabu search (`mts`, `mts_numba`, `mts_strong`), DCQO
  surrogate (`dcqo_sim`, `dcqo_mps`, `dcqo_finite`), benchmarks/analysis
  (`bench_*`, `analyze_*`), figures (`make_paper_figs.py`), tests (`test_*`).
- `results/labs/` — all result JSON (the source of every number in the paper),
  incl. `diversity/`, `chiscan/`, `entanglement/`.
- `docs/` — verbatim DCQO spec extraction and Appendix F reconstruction notes.

## Reproduce
```bash
pip install numpy scipy numba
pytest labs/                      # validation suite (spec-faithful)
python labs/make_paper_figs.py    # regenerate paper figures
```

## Cite
See `CITATION` / the paper. Code MIT, data CC-BY-4.0.
