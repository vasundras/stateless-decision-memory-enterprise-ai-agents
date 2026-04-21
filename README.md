# Stateless Decision Memory for Enterprise AI Agents

Reproducibility artifacts for the paper **"Stateless Decision Memory for Enterprise AI Agents"** by Vasundra Srinivasan. This repository contains the full evaluation harness, the raw run outputs, the statistical artifacts, the figures, and the compiled paper.

## What is the paper about

Enterprise deployment of long-horizon decision agents in regulated domains (mortgage underwriting, claims adjudication, clinical review, tax examination) is dominated by retrieval-augmented pipelines despite the research literature producing a decade of sophisticated stateful memory architectures. The paper argues this reflects a hidden requirement: regulated deployment is load-bearing on four systems properties (deterministic replay, auditable rationale, multi-tenant isolation, statelessness for horizontal scale). Stateful memory architectures violate these properties by construction.

The paper proposes **Deterministic Projection Memory (DPM)**, an architecture that treats agent memory as an append-only event log plus a single task-conditioned projection at decision time. On ten regulated decisioning cases at three memory budgets, DPM matches summarization-based memory at generous budgets and strictly outperforms it when memory budget binds: at a 20x compression ratio, DPM improves factual precision by +0.52 (Cohen's h=1.17, p=0.0014) and reasoning coherence by +0.53 (h=1.13, p=0.0034), paired permutation test at n=10. DPM is additionally 7-15x faster than the stateful baseline at binding budgets because it makes one LLM call at decision time instead of N calls.

The full paper is in `paper/systems_paper.pdf`.

## Repository layout

```
paper/
  systems_paper.tex        LaTeX source of the paper
  systems_paper.pdf        Compiled paper, 16 pages
  arxiv_metadata.txt       Title, abstract, categories for arXiv submission

pilot/
  cases.py                 Small-case pool (loan_001, claim_001) used for the determinism study
  cases_large.py           LongHorizon-Bench cases (5 loan + 5 claim, 26k-28k chars each)
  conditions.py            Memory-architecture implementations: DPM, Summ-only
  metrics.py               FRP / RCS / EDA / CRR scoring code
  run_dpm_full.py          Main runner for Experiment 1 (three budgets x two conditions x ten cases)
  run_summ_det_one.py      Per-replay runner for Experiment 2 (determinism)
  consolidate_determinism.py  Merges determinism shards and computes edit distances
  dpm_stats.py             Paired permutation tests + paired-bootstrap CI + Cohen's h
  make_paper2_figures.py   Generates the four figures at 300 dpi
  run_dpm.py               Legacy small-case runner, retained for replay completeness

results/
  stats/
    dpm_full_results.json       Raw per-run outputs for Experiment 1 (all budgets, both conditions)
    dpm_full_stats.json         Paired permutation + effect sizes per (budget, metric) cell
    determinism_results.json    Per-replay records for Experiment 2
    determinism_stats.json      Unique-hash fraction and edit-distance summary per case
  figures/
    fig1_dpm_vs_summ_budgets.png    Four-axis bar chart, DPM vs Summ-only, three budgets
    fig2_determinism_drift.png       Byte-hash uniqueness + 200-char edit distance
    fig3_compression_scaling.png     DPM advantage scaling with compression ratio
    fig4_enterprise_properties.png   Qualitative table of enterprise properties per architecture

PREREGISTRATION.md         Hypotheses, metrics, statistical plan registered before runs
requirements.txt           Python package pins
LICENSE                    MIT
```

## How to reproduce

### 1. Install

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set the API key

Create a `.env` file in the repository root:

```
ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Run Experiment 1 (decision quality across budgets)

```
python pilot/run_dpm_full.py
```

This runs both DPM and Summ-only on all ten LongHorizon-Bench cases at three memory budgets (tight 1,338 / moderate 5,352 / loose 13,381 characters). Raw outputs are written to `pilot/stage6/dpm_full_results.json`. Expected runtime: approximately 60-90 minutes against the Anthropic API.

Then compute statistics:

```
python pilot/dpm_stats.py
```

This produces `pilot/stage6/dpm_full_stats.json` with paired permutation p-values, paired-bootstrap 95% CIs, and Cohen's h for every (budget, metric) cell.

### 4. Run Experiment 2 (determinism)

```
# Large-case DPM (3 cases x 10 replays)
for case in loan_L01 loan_L04 claim_C01; do
  for r in $(seq 0 9); do
    python pilot/run_summ_det_one.py DPM $case $r large
  done
done

# Small-case head-to-head (2 cases x 2 conditions x 10 replays)
for case in loan_001 claim_001; do
  for cond in DPM Summ-only; do
    for r in $(seq 0 9); do
      python pilot/run_summ_det_one.py $cond $case $r small
    done
  done
done

# Consolidate shards and compute edit distances
python pilot/consolidate_determinism.py
```

### 5. Generate figures

```
python pilot/make_paper2_figures.py
```

Writes the four PNGs at 300 dpi into `results/figures/` (assuming the results/stats JSONs are in place).

## Reproducibility notes

- **Model.** All agent and judge calls use `claude-haiku-4-5-20251001` at temperature 0.
- **Seed.** Experimental seed `20260420` is set in the call stack where the API accepts one.
- **Determinism.** Temperature zero does not produce strict byte determinism against the live Anthropic API (Section 7 of the paper documents this). Bit-exact replay requires pairing DPM with a pinned deterministic inference runtime.
- **Cost.** Full Experiment 1 across all cells runs approximately $2-4 in API spend. Experiment 2 runs approximately $1-2.

## Citation

```
@article{srinivasan2026stateless,
  title={Stateless Decision Memory for Enterprise AI Agents},
  author={Srinivasan, Vasundra},
  journal={arXiv preprint arXiv:TBD},
  year={2026}
}
```

## Companion paper

The four-axis decision-alignment framework (FRP, RCS, EDA, CRR) used as the measurement instrument in this paper is introduced in the companion paper *"Four-Axis Decision Alignment for Long-Horizon Enterprise AI Agents"* (arXiv:TBD). This paper uses the framework as an instrument; the architectural argument does not depend on it.

## License

MIT. See `LICENSE`.
