# AdaMem Camera-Ready Code and Data

This directory is the public artifact for **“AdaMem: Learning What to Remember
with Adaptive Memory Policies for Personalized Agents.”**

The release contains:

- the five-story synthetic AdaMem-Bench used in the main evaluation;
- executable code for Full Context, Ideal Memory, Mem0, and AdaMem;
- minimal sufficient statistics for reproducing the main effectiveness tables;
- paper-facing summaries for policy learning/execution, cross-family judging,
  twenty-story scaling, mixed-use traffic, data quality, and retrieval
  attribution;
- one zero-cost command that regenerates all numerical Camera-Ready tables and
  Figure 2 without an API key.

No provider URL, credential, internal gateway name, or private request log is
included. Only this `artifact/` directory is intended for public release.

## Layout

```text
artifact/
├── data/adamem_bench/          # five synthetic ten-week stories (IDs 1..5)
├── results/                    # sufficient statistics and compact annotations
├── repro/                      # zero-cost Camera-Ready reproduction
├── analysis/run_paper_judge.py # optional re-judging of new main runs
├── run_{fc,id,m0,adamem}.py    # main method runners
├── run_paper_matrix.py         # full 4 methods × 2 extractors × 2 feedback modes
├── prepare_data.py             # synthetic benchmark generation/validation
├── .env.example                # placeholder-only endpoint configuration
└── scripts/security_audit.py   # release safety scan
```

## Reproduce the Camera-Ready results without API access

```bash
python -m pip install -r requirements-repro.txt
cd repro
python run_all.py
```

Outputs are written to `repro/out/`:

| Camera-Ready result | Output |
|---|---|
| Table 1: QA accuracy and memory volume | `table1_main_results.csv` |
| Table 2: Extraction F1 and Recall@5 | `table2_extraction_retrieval.csv` |
| Table 3: Key Recall and Noise Rejection | `table3_policy_execution.csv` |
| Figure 2: policy dynamics | `figure2_policy_dynamics.pdf` |
| Cross-family QA judging | `cross_family_judging.csv` |
| Appendix: twenty-story scaling | `appendix_scaling.csv` |
| Appendix: mixed instruction traffic | `appendix_mixed_traffic.csv` |
| Appendix: data quality | `appendix_data_quality.csv` |
| Appendix: retrieval attribution | `appendix_retrieval_attribution.csv` |

`run_all.py` contains assertions for the paper's key values and fails if the
bundled artifacts no longer reproduce them.

## Run the main experiment matrix with your own APIs

The main matrix supports both Camera-Ready extraction models and feedback modes:

- extractors: `deepseek-v4-flash`, `gemini-3.5-flash`;
- feedback: `explicit`, `implicit`;
- methods: `fc`, `id`, `m0`, `adamem`;
- stories: public IDs `1..5`.

Configure your own OpenAI-compatible chat and embedding services:

```bash
cp .env.example .env
# Edit .env locally. Never commit it.
python -m pip install -r requirements.txt
python run_paper_matrix.py --dry-run
python run_paper_matrix.py
```

Example single-cell run:

```bash
python run_adamem.py \
  --story 1 --weeks 10 \
  --fbmode explicit \
  --memory-model deepseek-v4-flash
```

New artifacts are written to `exp/main/`, which is created at runtime and is
not part of the public package.
Provider-specific model identifiers may differ. In that case, map the public
model names in your own gateway or adjust `MEMORY_MODEL_CHOICES` and the fixed
answer/judge model constants in `common.py`.

## What can and cannot be rerun

- **Fully executable:** five-story main matrix and its extraction/retrieval
  judging, using user-provided endpoints.
- **Zero-cost reproducible:** all Camera-Ready table/figure values from
  released sufficient statistics and compact derived annotations.
- **Offline reproduction:** the additional 20-story, mixed-use,
  policy-audit, retrieval-attribution, cross-family-judge, and data-QC runs.
  Their compact per-story or aggregate evidence is released in `results/`, and
  `repro/run_all.py` deterministically reconstructs the reported values.

These sufficient statistics preserve the evidence needed to verify the paper.

## Story renumbering

The benchmark uses public story IDs `1..5`.

## Safety and privacy

The benchmark conversations are synthetic and contain no private user data.
Before publishing or after editing the artifact, run:

```bash
python scripts/security_audit.py
```

The audit rejects likely secrets, private/internal endpoints, absolute cluster
paths, and credential files. Endpoint values are read only from local
environment variables, and runtime diagnostics redact their values.

## Licenses

- Code: MIT (`LICENSE`).
- Synthetic benchmark and released result data: CC BY 4.0
  (`licenses/DATA_LICENSE.txt`).
