# Camera-Ready Result Map

This file maps each reported Camera-Ready result to its released evidence and
reproduction output.

| Paper result | Released source | Reproduction output |
|---|---|---|
| Table 1: QA accuracy and memory volume | `results/main_five_story.json` | `repro/out/table1_main_results.csv` |
| Table 2: Extraction F1 and Recall@5 | `results/main_five_story.json` | `repro/out/table2_extraction_retrieval.csv` |
| Figure 2: policy alignment and update direction | `results/policy_alignment_*.csv` | `repro/out/figure2_policy_dynamics.pdf` |
| Table 3: Key Recall and Noise Rejection | `results/policy_execution.csv` | `repro/out/table3_policy_execution.csv` |
| Cross-family QA judging | `results/cross_family_*.{json,csv}` | `repro/out/cross_family_judging.csv` |
| Appendix scaling experiment | `results/scaling_story_accuracy.csv` | `repro/out/appendix_scaling.csv` |
| Appendix mixed-traffic experiment | `results/mixed_traffic.json` | `repro/out/appendix_mixed_traffic.csv` |
| Appendix data-quality audit | `results/data_quality.json` | `repro/out/appendix_data_quality.csv` |
| Appendix retrieval attribution | `results/retrieval_attribution.json` | `repro/out/appendix_retrieval_attribution.csv` |

## Main sufficient statistics

`results/main_five_story.json` contains one row per
method/extractor/feedback/story cell, with only the counts needed to recompute:

- QA accuracy;
- mean final memory volume;
- Extraction F1;
- Recall@5.

Full reruns write detailed artifacts under `exp/main/`.

## Public story IDs

All benchmark data and result files use story IDs `1..5`.
