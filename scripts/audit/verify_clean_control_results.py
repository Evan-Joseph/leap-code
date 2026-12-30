#!/usr/bin/env python3
"""Verify synced same-domain task-restatement control results.

This script is intentionally read-only. It checks that a synced
`generic_task_control_clean_eval5_step5000` directory contains one
`final_score.json` per VLABench dimension, reproduces the manuscript row,
and reports whether the files are structured enough for paired bootstrap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


EXPECTED_DIMENSIONS = {
    "MeshAndTexture": 28.89,
    "SemanticUnderstanding": 24.89,
    "SpatialAwareness": 30.00,
    "PhysicsLaw": 26.67,
    "ComplexReasoning": 11.13,
    "Commonsense": 24.00,
}
EXPECTED_AVERAGE = 25.15


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_scores(obj: Any) -> list[float]:
    scores: list[float] = []
    if isinstance(obj, dict):
        for value in obj.values():
            if isinstance(value, dict):
                if isinstance(value.get("total_score"), (int, float)):
                    scores.append(float(value["total_score"]))
                else:
                    scores.extend(collect_scores(value))
            elif isinstance(value, list):
                scores.extend(collect_scores(value))
    elif isinstance(obj, list):
        for value in obj:
            scores.extend(collect_scores(value))
    return scores


def infer_dimension(path: Path) -> str | None:
    parts = set(path.parts)
    for dim in EXPECTED_DIMENSIONS:
        if dim in parts:
            return dim
    aliases = {
        "Mesh": "MeshAndTexture",
        "Texture": "MeshAndTexture",
        "Semantic": "SemanticUnderstanding",
        "Spatial": "SpatialAwareness",
        "Physics": "PhysicsLaw",
        "Complex": "ComplexReasoning",
        "Common": "Commonsense",
        "CommenSence": "Commonsense",
    }
    for part in path.parts:
        for needle, dim in aliases.items():
            if needle.lower() in part.lower():
                return dim
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "result_dir",
        nargs="?",
        default="代码与数据/results/evals/vlabench/leap/generic_task_control_clean_eval5_step5000",
        help="Synced clean-control result directory.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Allowed absolute difference after rounding-level reproduction.",
    )
    args = parser.parse_args()

    root = Path(args.result_dir)
    if not root.exists():
        print(f"missing_result_dir: {root}")
        print("expected: sync generic_task_control_clean_eval5_step5000 here or pass its path")
        return 2

    files = sorted(root.rglob("final_score.json"))
    if not files:
        print(f"missing_final_score_json: {root}")
        return 2

    by_dim: dict[str, Path] = {}
    for path in files:
        dim = infer_dimension(path)
        if dim and dim not in by_dim:
            by_dim[dim] = path

    missing = [dim for dim in EXPECTED_DIMENSIONS if dim not in by_dim]
    if missing:
        print(f"missing_dimensions: {', '.join(missing)}")
        print("found_files:")
        for path in files:
            print(f"- {path}")
        return 2

    observed: dict[str, float] = {}
    sample_counts: dict[str, int] = {}
    for dim, path in sorted(by_dim.items()):
        scores = collect_scores(load_json(path))
        if not scores:
            print(f"no_total_score_values: {dim} {path}")
            return 2
        observed[dim] = mean(scores)
        sample_counts[dim] = len(scores)

    macro_avg = mean(observed.values())

    print("dimension,observed,expected,abs_diff,samples,file")
    failed = False
    for dim in EXPECTED_DIMENSIONS:
        diff = abs(observed[dim] - EXPECTED_DIMENSIONS[dim])
        if diff > args.tolerance:
            failed = True
        print(
            f"{dim},{observed[dim]:.4f},{EXPECTED_DIMENSIONS[dim]:.2f},"
            f"{diff:.4f},{sample_counts[dim]},{by_dim[dim]}"
        )

    avg_diff = abs(macro_avg - EXPECTED_AVERAGE)
    if avg_diff > args.tolerance:
        failed = True
    print(f"macro_average,{macro_avg:.4f},{EXPECTED_AVERAGE:.2f},{avg_diff:.4f},,")

    matched_scope = "yes" if len(set(sample_counts.values())) <= 1 else "check_keys"
    print(f"bootstrap_input_ready: {matched_scope}")
    print("note: this script checks local reproduction only; paired bootstrap still needs key alignment.")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
