#!/usr/bin/env python3
"""Validate the public artifact layout and Camera-Ready reproduction outputs."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def require(path: Path) -> None:
    if not path.exists():
        raise AssertionError(f"missing required artifact: {path.relative_to(ROOT)}")


def main() -> int:
    for story in range(1, 6):
        story_dir = ROOT / "data" / "adamem_bench" / f"story_{story}"
        for name in ("character_profiles.json", "outline.json", "test_qa.json"):
            require(story_dir / name)
        for week in range(1, 11):
            require(story_dir / f"week{week}.json")
        qa = json.loads((story_dir / "test_qa.json").read_text(encoding="utf-8"))
        assert qa["story_id"] == story
        assert len(qa["test_questions"]) == 100

    stats_path = ROOT / "results" / "main_five_story.json"
    require(stats_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))["rows"]
    assert len(stats) == 60
    assert {row["story_id"] for row in stats} == {1, 2, 3, 4, 5}

    subprocess.run(
        [sys.executable, str(ROOT / "repro" / "run_all.py")],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "security_audit.py")],
        cwd=ROOT,
        check=True,
    )

    table1 = list(
        csv.DictReader(
            (ROOT / "repro" / "out" / "table1_main_results.csv").open()
        )
    )
    assert len(table1) == 4
    assert {
        (row["extractor"], row["feedback"]) for row in table1
    } == {
        ("deepseek-v4-flash", "explicit"),
        ("deepseek-v4-flash", "implicit"),
        ("gemini-3.5-flash", "explicit"),
        ("gemini-3.5-flash", "implicit"),
    }
    print("Artifact verification passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
