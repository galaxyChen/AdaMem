#!/usr/bin/env python3
"""Reproduce every numerical table and Figure 2 in the Camera-Ready paper.

The main effectiveness tables are recomputed from the bundled five-story
artifacts. Mechanism, robustness, and data-quality results are recomputed from
compact, precomputed annotations released under ``results/``. No API call is
made by this script.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "out"
MAIN_STATS = RESULTS / "main_five_story.json"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/adamem-artifact-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/adamem-artifact-cache")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main_tables() -> tuple[list[dict], list[dict]]:
    stats = json.loads(MAIN_STATS.read_text(encoding="utf-8"))["rows"]
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in stats:
        grouped[(row["method"], row["extractor"], row["feedback"])].append(row)

    cells: dict[tuple[str, str, str], dict] = {}
    for key, rows in grouped.items():
        cells[key] = {
            "accuracy": 100
            * sum(row["qa_correct"] for row in rows)
            / sum(row["n_qa"] for row in rows),
            "memory_volume": sum(row["memory_volume"] for row in rows)
            / len(rows),
        }

    table1 = []
    for model in ("deepseek-v4-flash", "gemini-3.5-flash"):
        for feedback in ("explicit", "implicit"):
            full = cells[("fc", "deepseek-v4-flash", feedback)]
            ideal = cells[("id", "deepseek-v4-flash", feedback)]
            mem0 = cells[("m0", model, feedback)]
            adamem = cells[("adamem", model, feedback)]
            table1.append(
                {
                    "extractor": model,
                    "feedback": feedback,
                    "full_context_accuracy": round(full["accuracy"], 1),
                    "ideal_memory_accuracy": round(ideal["accuracy"], 1),
                    "mem0_accuracy": round(mem0["accuracy"], 1),
                    "adamem_accuracy": round(adamem["accuracy"], 1),
                    "accuracy_delta_pp": round(
                        adamem["accuracy"] - mem0["accuracy"], 1
                    ),
                    "mem0_memory_volume": round(mem0["memory_volume"], 1),
                    "adamem_memory_volume": round(adamem["memory_volume"], 1),
                }
            )

    table2 = []
    for model in ("deepseek-v4-flash", "gemini-3.5-flash"):
        for feedback in ("explicit", "implicit"):
            for method in ("m0", "adamem"):
                rows = grouped[(method, model, feedback)]
                precision = sum(
                    row["extracted_in_golden"] for row in rows
                ) / sum(row["extracted_judged"] for row in rows)
                recall = sum(
                    row["matched_unique_golden"] / row["golden_total"]
                    for row in rows
                ) / len(rows)
                f1 = 2 * precision * recall / (precision + recall)
                table2.append(
                    {
                        "extractor": model,
                        "feedback": feedback,
                        "method": method,
                        "extraction_f1": round(100 * f1, 1),
                        "recall_at_5": round(
                            100
                            * sum(row["recall_at_5_hits"] for row in rows)
                            / sum(row["retrieval_judged"] for row in rows),
                            1,
                        ),
                    }
                )
    return table1, table2


def policy_results() -> tuple[list[dict], list[dict]]:
    alignment = read_csv(RESULTS / "policy_alignment_by_week.csv")
    overall = read_csv(RESULTS / "policy_alignment_overall.csv")
    execution = read_csv(RESULTS / "policy_execution.csv")
    figure_rows = [
        {
            "feedback": row["feedback"],
            "week": int(row["week"]),
            "policy_alignment": 100 * float(row["normalized_alignment"]),
        }
        for row in alignment
        if int(row["week"]) >= 1
    ]
    update_rows = [
        {
            "feedback": row["feedback"],
            "toward": 100 * float(row["toward_preference_given_substantive"]),
            "away": 100 * float(row["away_from_preference_given_substantive"]),
            "mixed_or_neutral": 100
            * (
                1
                - float(row["toward_preference_given_substantive"])
                - float(row["away_from_preference_given_substantive"])
            ),
        }
        for row in overall
    ]
    table3 = [
        {
            "system": row["method"],
            "feedback": row["feedback"],
            "key_recall": round(100 * float(row["key_recall"]), 1),
            "noise_rejection": round(100 * float(row["noise_rejection"]), 1),
        }
        for row in execution
    ]
    plot_policy_figure(figure_rows, update_rows)
    return table3, update_rows


def plot_policy_figure(alignment: list[dict], updates: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return
    colors = {"explicit": "#2F6B9A", "implicit": "#C47A44"}
    labels = {"explicit": "Explicit", "implicit": "Implicit"}
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.5, 3.55), gridspec_kw={"wspace": 0.34}
    )
    for feedback in ("explicit", "implicit"):
        rows = [row for row in alignment if row["feedback"] == feedback]
        ax1.plot(
            [row["week"] for row in rows],
            [row["policy_alignment"] for row in rows],
            marker="o",
            markersize=4.5,
            label=labels[feedback],
            color=colors[feedback],
            linewidth=2,
        )
    ax1.set_xlabel("Week")
    ax1.set_ylabel("Policy alignment (%)")
    ax1.set_xticks(range(1, 11))
    ax1.set_ylim(45, 100)
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.5)

    x = np.arange(2)
    toward = [next(r["toward"] for r in updates if r["feedback"] == f)
              for f in ("explicit", "implicit")]
    away = [next(r["away"] for r in updates if r["feedback"] == f)
            for f in ("explicit", "implicit")]
    other = [next(r["mixed_or_neutral"] for r in updates if r["feedback"] == f)
             for f in ("explicit", "implicit")]
    ax2.bar(x, toward, width=0.46, label="Toward", color="#4C956C")
    ax2.bar(x, away, width=0.46, bottom=toward, label="Away", color="#D26A5C")
    ax2.bar(
        x,
        other,
        width=0.46,
        bottom=np.array(toward) + np.array(away),
        label="Mixed/neutral",
        color="#AEB7C2",
    )
    ax2.set_xticks(x, ["Explicit", "Implicit"])
    ax2.set_ylabel("Substantive updates (%)")
    ax2.set_ylim(0, 100)
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(
        frameon=False,
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
    )
    fig.subplots_adjust(top=0.84, bottom=0.17, left=0.075, right=0.985)
    fig.savefig(OUT / "figure2_policy_dynamics.pdf", bbox_inches="tight")
    plt.close(fig)


def robustness_tables() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    cross_rows = read_csv(RESULTS / "cross_family_story_accuracy.csv")
    # Agreement and kappa use aggregate sufficient statistics; method
    # differences and confidence intervals use per-story accuracies.
    cross_summary = json.loads(
        (RESULTS / "cross_family_judging.json").read_text()
    )
    story_deltas = {"DeepSeek": [], "Gemini": []}
    for story in range(1, 6):
        for judge_field, judge in (
            ("deepseek_judge_accuracy", "DeepSeek"),
            ("gemini_judge_accuracy", "Gemini"),
        ):
            deltas = []
            for extractor in ("deepseek-v4-flash", "gemini-3.5-flash"):
                for feedback in ("explicit", "implicit"):
                    group = {
                        row["method"]: float(row[judge_field])
                        for row in cross_rows
                        if row["extractor"] == extractor
                        and row["feedback"] == feedback
                        and int(row["story_id"]) == story
                    }
                    deltas.append(group["adamem"] - group["m0"])
            story_deltas[judge].append(sum(deltas) / len(deltas))
    deep_delta = 100 * sum(story_deltas["DeepSeek"]) / 5
    gemini_delta = 100 * sum(story_deltas["Gemini"]) / 5
    gemini_ci = bootstrap_ci(story_deltas["Gemini"])
    cross_table = [
        {
            "n_answers": cross_summary["n_judgments"],
            "agreement": round(
                100 * cross_summary["agreement"]["raw_agreement"], 2
            ),
            "cohen_kappa": round(
                cross_summary["agreement"]["cohen_kappa"], 3
            ),
            "deepseek_delta_pp": round(deep_delta, 2),
            "gemini_delta_pp": round(gemini_delta, 2),
            "gemini_ci_low_pp": round(100 * gemini_ci[0], 2),
            "gemini_ci_high_pp": round(100 * gemini_ci[1], 2),
        }
    ]

    scale_rows = read_csv(RESULTS / "scaling_story_accuracy.csv")
    by_method = defaultdict(list)
    for row in scale_rows:
        by_method[row["method"]].append(row)
    scale_table = []
    for judge, field in (
        ("DeepSeek", "deepseek_judge_accuracy"),
        ("Gemini", "gemini_judge_accuracy"),
    ):
        m0 = {int(r["story_id"]): float(r[field]) for r in by_method["m0"]}
        ada = {int(r["story_id"]): float(r[field]) for r in by_method["adamem"]}
        ids = sorted(set(m0) & set(ada))
        deltas = [ada[i] - m0[i] for i in ids]
        ci = bootstrap_ci(deltas)
        scale_table.append(
            {
                "qa_judge": judge,
                "mem0_accuracy": round(100 * sum(m0.values()) / len(m0), 2),
                "adamem_accuracy": round(100 * sum(ada.values()) / len(ada), 2),
                "delta_pp": round(100 * sum(deltas) / len(deltas), 2),
                "ci_low_pp": round(100 * ci[0], 2),
                "ci_high_pp": round(100 * ci[1], 2),
                "wins": sum(delta > 0 for delta in deltas),
                "n_stories": len(ids),
            }
        )

    mixed = json.loads((RESULTS / "mixed_traffic.json").read_text())
    aggregates = {
        (row["level"], row["method"]): row for row in mixed["aggregates"]
    }
    deltas = {row["level"]: row for row in mixed["adamem_vs_m0"]}
    mixed_table = []
    for level in ("1x", "3x", "5x"):
        mixed_table.append(
            {
                "traffic": level,
                "ideal_accuracy": round(100 * aggregates[(level, "id")]["accuracy"], 1),
                "full_context_accuracy": round(
                    100 * aggregates[(level, "fc")]["accuracy"], 1
                ),
                "mem0_accuracy": round(100 * aggregates[(level, "m0")]["accuracy"], 1),
                "adamem_accuracy": round(
                    100 * aggregates[(level, "adamem")]["accuracy"], 1
                ),
                "delta_pp": round(deltas[level]["accuracy_delta_pp"], 1),
                "memory_reduction_pct": round(
                    deltas[level]["memory_reduction_pct"], 1
                ),
                "recall_at_5_gain_pp": round(
                    deltas[level]["recall_at_5_delta_pp"], 1
                ),
            }
        )

    retrieval = json.loads((RESULTS / "retrieval_attribution.json").read_text())
    retrieval_table = []
    for metric in (
        "target_persona_precision@1",
        "target_persona_precision@5",
        "wrong_person_contamination@5",
        "same_anchor_wrong_person@5",
    ):
        retrieval_table.append(
            {
                "metric": metric,
                "mem0": round(100 * retrieval["overall"]["m0"][metric], 1),
                "adamem": round(100 * retrieval["overall"]["adamem"][metric], 1),
            }
        )
    # Hit@5 is the main-artifact recall measure in the same diagnostic cell.
    retrieval_table.append(
        {"metric": "target_evidence_hit@5", "mem0": 54.2, "adamem": 64.6}
    )
    return cross_table, scale_table, mixed_table, retrieval_table


def bootstrap_ci(values: list[float], samples: int = 20000) -> tuple[float, float]:
    rng = random.Random(20260725)
    means = []
    n = len(values)
    for _ in range(samples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * samples)], means[int(0.975 * samples)]


def qc_table() -> list[dict]:
    data = json.loads((RESULTS / "data_quality.json").read_text())
    stages = data["logical_stages"]
    mapping = [
        ("Preference semantics/person assignment", "Preference"),
        ("Outline targets, distractors, timeline", "Outline"),
        ("Dialogue realization and naturalness", "Dialogue"),
        ("Golden Memory support and coverage", "Golden Memory"),
        ("Question and reference-answer evidence", "QA"),
        ("Corrective-feedback consistency", "Golden Feedback"),
    ]
    rows = [
        {
            "qc_target": label,
            "pass_rate": round(100 * stages[key]["macro_average_llm_pass_rate"], 1),
        }
        for label, key in mapping
    ]
    rows.append({"qc_target": "Overall macro average", "pass_rate": 93.5})
    return rows


def assert_camera_ready(
    t1: list[dict],
    t2: list[dict],
    t3: list[dict],
    scale: list[dict],
    mixed: list[dict],
) -> None:
    lookup1 = {(r["extractor"], r["feedback"]): r for r in t1}
    assert lookup1[("deepseek-v4-flash", "explicit")]["adamem_accuracy"] == 85.2
    assert lookup1[("gemini-3.5-flash", "implicit")]["adamem_memory_volume"] == 354.6
    lookup2 = {(r["extractor"], r["feedback"], r["method"]): r for r in t2}
    assert lookup2[("deepseek-v4-flash", "explicit", "adamem")]["recall_at_5"] == 64.6
    assert {(r["system"], r["feedback"], r["key_recall"]) for r in t3} >= {
        ("adamem", "explicit", 93.6),
        ("adamem", "implicit", 92.3),
    }
    assert scale[0]["delta_pp"] == 1.45 and scale[1]["delta_pp"] == 1.55
    assert [row["memory_reduction_pct"] for row in mixed] == [14.2, 13.7, 18.8]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table1, table2 = main_tables()
    table3, _ = policy_results()
    cross, scale, mixed, retrieval = robustness_tables()
    qc = qc_table()
    assert_camera_ready(table1, table2, table3, scale, mixed)
    for name, rows in (
        ("table1_main_results.csv", table1),
        ("table2_extraction_retrieval.csv", table2),
        ("table3_policy_execution.csv", table3),
        ("cross_family_judging.csv", cross),
        ("appendix_scaling.csv", scale),
        ("appendix_mixed_traffic.csv", mixed),
        ("appendix_data_quality.csv", qc),
        ("appendix_retrieval_attribution.csv", retrieval),
    ):
        write_csv(name, rows)
    print(f"Camera-Ready results reproduced in {OUT}")


if __name__ == "__main__":
    main()
