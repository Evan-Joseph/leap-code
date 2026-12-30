#!/usr/bin/env python3
"""
Summarize training-matched experiment runs into a unified table.

This script is designed for fairness-focused comparisons such as:
- Base (0-shot)
- LoRA-SFT
- Full-SFT

Input run format:
  --run LABEL=RESULT_ROOT
  --run LABEL=RESULT_ROOT::MODEL_HINT

Where RESULT_ROOT contains per-dimension folders, e.g.
  results/qwen3_2b_0shot_steps/
    M&T/checkpoint-5000/final_score.json
    CommonSense/checkpoint-5000/final_score.json

If MODEL_HINT is provided, the script prefers model directories whose names
contain the hint (e.g. "checkpoint-5000", "Baseline", "output_lora_standard").
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DIMENSIONS_DEFAULT = ["M&T", "CommonSense", "Semantic", "Spatial", "PhysicsLaw", "Complex"]

# Canonical dimension -> compatible on-disk aliases.
DIMENSION_ALIASES = {
    "M&T": ["M&T", "MandT", "mesh_texture"],
    "CommonSense": ["CommonSense", "CommenSence", "common_sense"],
    "Semantic": ["Semantic"],
    "Spatial": ["Spatial"],
    "PhysicsLaw": ["PhysicsLaw", "PhysicalLaw", "physics_law"],
    "Complex": ["Complex"],
}


@dataclass
class RunSpec:
    label: str
    root: Path
    model_hint: Optional[str]


@dataclass
class RunSummary:
    label: str
    root: str
    model_hint: Optional[str]
    per_dimension: Dict[str, Optional[float]]
    overall_avg: Optional[float]
    notes: List[str]


def parse_run_spec(spec: str, repo_root: Path) -> RunSpec:
    if "=" not in spec:
        raise ValueError(f"Invalid --run format: {spec}. Expected LABEL=PATH or LABEL=PATH::HINT")

    label, right = spec.split("=", 1)
    label = label.strip()
    right = right.strip()

    model_hint = None
    if "::" in right:
        path_str, model_hint = right.split("::", 1)
        path_str = path_str.strip()
        model_hint = model_hint.strip() or None
    else:
        path_str = right

    path = Path(path_str)
    if not path.is_absolute():
        path = (repo_root / path).resolve()

    return RunSpec(label=label, root=path, model_hint=model_hint)


def resolve_dimension_dir(run_root: Path, dim_name: str) -> Tuple[Optional[Path], List[str]]:
    """
    Resolve canonical dimension name to an existing directory under run_root.
    """
    notes: List[str] = []
    candidates = DIMENSION_ALIASES.get(dim_name, [dim_name])
    for c in candidates:
        p = run_root / c
        if p.exists():
            if c != dim_name:
                notes.append(f"dimension alias used: {dim_name} -> {c}")
            return p, notes
    notes.append(f"missing dimension dir (aliases tried: {candidates}): {run_root}")
    return None, notes


def load_dimension_score(dim_dir: Path, model_hint: Optional[str]) -> Tuple[Optional[float], List[str]]:
    notes: List[str] = []
    if not dim_dir.exists():
        notes.append(f"missing dimension dir: {dim_dir}")
        return None, notes

    candidates = list(dim_dir.glob("*/final_score.json"))
    if not candidates:
        notes.append(f"no final_score.json under {dim_dir}")
        return None, notes

    if model_hint:
        filtered = [p for p in candidates if model_hint in p.parent.name]
        if filtered:
            candidates = filtered
        else:
            notes.append(f"hint '{model_hint}' not matched in {dim_dir.name}, fallback to latest")

    if len(candidates) > 1:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        notes.append(
            f"multiple candidates in {dim_dir.name}, selected latest: {candidates[0].parent.name}"
        )

    score_path = candidates[0]
    with open(score_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    scores: List[float] = []
    for task_data in payload.values():
        if not isinstance(task_data, dict):
            continue
        for example_score in task_data.values():
            if isinstance(example_score, dict) and "total_score" in example_score:
                scores.append(float(example_score["total_score"]))

    if not scores:
        notes.append(f"no total_score found in {score_path}")
        return None, notes

    return statistics.mean(scores), notes


def summarize_run(spec: RunSpec, dimensions: List[str]) -> RunSummary:
    notes: List[str] = []
    per_dimension: Dict[str, Optional[float]] = {}

    for dim in dimensions:
        dim_dir, resolve_notes = resolve_dimension_dir(spec.root, dim)
        notes.extend(resolve_notes)
        if dim_dir is None:
            per_dimension[dim] = None
            continue
        dim_score, dim_notes = load_dimension_score(dim_dir, spec.model_hint)
        per_dimension[dim] = dim_score
        notes.extend(dim_notes)

    valid_scores = [v for v in per_dimension.values() if v is not None]
    overall_avg = statistics.mean(valid_scores) if valid_scores else None

    return RunSummary(
        label=spec.label,
        root=str(spec.root),
        model_hint=spec.model_hint,
        per_dimension=per_dimension,
        overall_avg=overall_avg,
        notes=notes,
    )


def format_score(v: Optional[float]) -> str:
    return "N/A" if v is None else f"{v:.2f}"


def render_markdown(summaries: List[RunSummary], dimensions: List[str]) -> str:
    header = ["Run", *dimensions, "Avg"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    for s in summaries:
        row = [s.label]
        row.extend(format_score(s.per_dimension[d]) for d in dimensions)
        row.append(format_score(s.overall_avg))
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("## Run Metadata")
    for s in summaries:
        lines.append(f"- {s.label}: root=`{s.root}`, hint=`{s.model_hint or ''}`")
        if s.notes:
            for n in s.notes:
                lines.append(f"  - note: {n}")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize training-matched experiment matrix")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run spec: LABEL=PATH or LABEL=PATH::MODEL_HINT (repeatable)",
    )
    parser.add_argument(
        "--dimensions",
        nargs="+",
        default=DIMENSIONS_DEFAULT,
        help="Dimensions to summarize",
    )
    parser.add_argument(
        "--output_md",
        type=str,
        default=None,
        help="Optional markdown output path",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional json output path",
    )

    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    specs = [parse_run_spec(s, repo_root) for s in args.run]
    summaries = [summarize_run(spec, args.dimensions) for spec in specs]

    md_text = render_markdown(summaries, args.dimensions)
    print(md_text)

    if args.output_md:
        out_md = Path(args.output_md)
        if not out_md.is_absolute():
            out_md = (repo_root / out_md).resolve()
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")
        print(f"\n[Saved] markdown: {out_md}")

    if args.output_json:
        out_json = Path(args.output_json)
        if not out_json.is_absolute():
            out_json = (repo_root / out_json).resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "dimensions": args.dimensions,
            "runs": [
                {
                    "label": s.label,
                    "root": s.root,
                    "model_hint": s.model_hint,
                    "per_dimension": s.per_dimension,
                    "overall_avg": s.overall_avg,
                    "notes": s.notes,
                }
                for s in summaries
            ],
        }
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Saved] json: {out_json}")


if __name__ == "__main__":
    main()
