#!/usr/bin/env python3
"""
Analyze VLABench outputs into an Error Taxonomy report.

Target taxonomy (from rebuttal plan):
- missing_step
- order_error
- feasibility_issue
- hallucination

Additional bucket:
- format_error (model output cannot be parsed)

Input:
  --output_json  Path to model output.json
  --data_path    Path to one dimension dataset root (contains <task>/example*/...)
  --final_score_json (optional) Path to final_score.json for attaching score

Outputs:
  - per-example CSV
  - summary JSON
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def norm_params(params: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    entity = params.get("target_entity_name")
    container = params.get("target_container_name")
    entity = None if entity is None else str(entity)
    container = None if container is None else str(container)
    return entity, container


def skill_names(seq: List[Dict[str, Any]]) -> List[str]:
    out = []
    for x in seq:
        out.append(str(x.get("name", "")))
    return out


def skill_name_counter(seq: List[Dict[str, Any]]) -> Counter:
    return Counter(skill_names(seq))


def skill_tuple_counter(seq: List[Dict[str, Any]]) -> Counter:
    tuples = []
    for s in seq:
        name = str(s.get("name", ""))
        params = s.get("params") or {}
        entity, container = norm_params(params)
        tuples.append((name, entity, container))
    return Counter(tuples)


def order_violation_count(gt_seq: List[Dict[str, Any]], pred_seq: List[Dict[str, Any]]) -> int:
    """Count pairwise order inversions for matched skill names (ignoring params)."""
    gt_positions: Dict[str, List[int]] = defaultdict(list)
    for idx, name in enumerate(skill_names(gt_seq)):
        gt_positions[name].append(idx)

    # Convert each name's position list to queue-like index pointer
    ptr = {k: 0 for k in gt_positions.keys()}
    mapped_positions: List[int] = []

    for name in skill_names(pred_seq):
        if name not in gt_positions:
            continue
        i = ptr[name]
        if i >= len(gt_positions[name]):
            continue
        mapped_positions.append(gt_positions[name][i])
        ptr[name] += 1

    inversions = 0
    for i in range(len(mapped_positions)):
        for j in range(i + 1, len(mapped_positions)):
            if mapped_positions[i] > mapped_positions[j]:
                inversions += 1
    return inversions


def feasibility_mismatch_count(gt_seq: List[Dict[str, Any]], pred_seq: List[Dict[str, Any]]) -> int:
    """
    Estimate mismatches where skill name exists but entity/container pairing is wrong.
    """
    gt_by_name: Dict[str, Counter] = defaultdict(Counter)
    pred_by_name: Dict[str, Counter] = defaultdict(Counter)

    for s in gt_seq:
        name = str(s.get("name", ""))
        params = s.get("params") or {}
        gt_by_name[name][norm_params(params)] += 1

    for s in pred_seq:
        name = str(s.get("name", ""))
        params = s.get("params") or {}
        pred_by_name[name][norm_params(params)] += 1

    mismatch = 0
    all_names = set(gt_by_name.keys()) | set(pred_by_name.keys())
    for name in all_names:
        gt_name_total = sum(gt_by_name[name].values())
        pred_name_total = sum(pred_by_name[name].values())
        name_overlap = min(gt_name_total, pred_name_total)
        if name_overlap == 0:
            continue

        param_match = sum((gt_by_name[name] & pred_by_name[name]).values())
        mismatch += max(name_overlap - param_match, 0)

    return mismatch


def primary_category(flags: Dict[str, bool]) -> str:
    # Severity-oriented precedence
    if flags["format_error"]:
        return "format_error"
    if flags["missing_step"]:
        return "missing_step"
    if flags["hallucination"]:
        return "hallucination"
    if flags["feasibility_issue"]:
        return "feasibility_issue"
    if flags["order_error"]:
        return "order_error"
    return "clean"


def locate_gt(data_path: Path, task_name: str, example_id: str) -> Path:
    return data_path / task_name / f"example{example_id}" / "output" / "operation_sequence.json"


def maybe_load_final_scores(path: Optional[Path]) -> Dict[str, Dict[str, float]]:
    if path is None or not path.exists():
        return {}

    payload = load_json(path)
    out: Dict[str, Dict[str, float]] = {}
    for task, examples in payload.items():
        out[task] = {}
        for ex, score_dict in examples.items():
            if isinstance(score_dict, dict) and "total_score" in score_dict:
                out[task][str(ex)] = float(score_dict["total_score"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze error taxonomy from output.json")
    parser.add_argument("--output_json", required=True, help="Path to model output.json")
    parser.add_argument("--data_path", required=True, help="Path to dataset dimension root")
    parser.add_argument("--final_score_json", default=None, help="Optional final_score.json")
    parser.add_argument("--out_csv", default=None, help="Output per-example csv path")
    parser.add_argument("--out_json", default=None, help="Output summary json path")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]

    output_json = Path(args.output_json)
    if not output_json.is_absolute():
        output_json = (repo_root / output_json).resolve()

    data_path = Path(args.data_path)
    if not data_path.is_absolute():
        data_path = (repo_root / data_path).resolve()

    final_score_json: Optional[Path] = None
    if args.final_score_json:
        final_score_json = Path(args.final_score_json)
        if not final_score_json.is_absolute():
            final_score_json = (repo_root / final_score_json).resolve()
    else:
        candidate = output_json.parent / "final_score.json"
        if candidate.exists():
            final_score_json = candidate

    if not output_json.exists():
        raise FileNotFoundError(f"output.json not found: {output_json}")
    if not data_path.exists():
        raise FileNotFoundError(f"data_path not found: {data_path}")

    output_payload = load_json(output_json)
    score_map = maybe_load_final_scores(final_score_json)

    rows: List[Dict[str, Any]] = []
    primary_counter = Counter()
    flag_counter = Counter()

    for task_name, examples in output_payload.items():
        if task_name == "benchmeatinfo":
            continue
        if not isinstance(examples, dict):
            continue

        for example_id, pred in examples.items():
            ex_id = str(example_id)
            gt_path = locate_gt(data_path, task_name, ex_id)
            if not gt_path.exists():
                # skip silently but preserve trace in row
                rows.append(
                    {
                        "task": task_name,
                        "example": ex_id,
                        "total_score": score_map.get(task_name, {}).get(ex_id),
                        "gt_missing": True,
                        "format_error": False,
                        "missing_step": False,
                        "order_error": False,
                        "feasibility_issue": False,
                        "hallucination": False,
                        "primary_category": "gt_missing",
                        "missing_step_count": None,
                        "hallucination_count": None,
                        "order_violation_count": None,
                        "feasibility_mismatch_count": None,
                    }
                )
                primary_counter["gt_missing"] += 1
                continue

            gt_seq = load_json(gt_path).get("skill_sequence", [])

            format_error = isinstance(pred, dict) and ("format_error" in pred)
            if format_error:
                flags = {
                    "format_error": True,
                    "missing_step": False,
                    "order_error": False,
                    "feasibility_issue": False,
                    "hallucination": False,
                }
                pcat = primary_category(flags)
                primary_counter[pcat] += 1
                for k, v in flags.items():
                    if v:
                        flag_counter[k] += 1

                rows.append(
                    {
                        "task": task_name,
                        "example": ex_id,
                        "total_score": score_map.get(task_name, {}).get(ex_id),
                        "gt_missing": False,
                        **flags,
                        "primary_category": pcat,
                        "missing_step_count": None,
                        "hallucination_count": None,
                        "order_violation_count": None,
                        "feasibility_mismatch_count": None,
                    }
                )
                continue

            pred_seq = pred.get("skill_sequence", []) if isinstance(pred, dict) else []
            if not isinstance(pred_seq, list):
                pred_seq = []

            gt_skill_count = skill_name_counter(gt_seq)
            pred_skill_count = skill_name_counter(pred_seq)

            missing_step_count = int(sum((gt_skill_count - pred_skill_count).values()))
            hallucination_count = int(sum((pred_skill_count - gt_skill_count).values()))
            order_err_count = int(order_violation_count(gt_seq, pred_seq))
            feasibility_count = int(feasibility_mismatch_count(gt_seq, pred_seq))

            flags = {
                "format_error": False,
                "missing_step": missing_step_count > 0,
                "order_error": order_err_count > 0,
                "feasibility_issue": feasibility_count > 0,
                "hallucination": hallucination_count > 0,
            }

            pcat = primary_category(flags)
            primary_counter[pcat] += 1
            for k, v in flags.items():
                if v:
                    flag_counter[k] += 1

            rows.append(
                {
                    "task": task_name,
                    "example": ex_id,
                    "total_score": score_map.get(task_name, {}).get(ex_id),
                    "gt_missing": False,
                    **flags,
                    "primary_category": pcat,
                    "missing_step_count": missing_step_count,
                    "hallucination_count": hallucination_count,
                    "order_violation_count": order_err_count,
                    "feasibility_mismatch_count": feasibility_count,
                }
            )

    total = len(rows)
    gt_missing_count = sum(1 for r in rows if r.get("gt_missing", False))
    valid_examples = total - gt_missing_count

    summary = {
        "output_json": str(output_json),
        "data_path": str(data_path),
        "final_score_json": str(final_score_json) if final_score_json else None,
        "total_examples": total,
        "valid_examples": valid_examples,
        "gt_missing_examples": gt_missing_count,
        "primary_category_count": dict(primary_counter),
        "primary_category_rate": {
            k: (v / total if total else 0.0) for k, v in primary_counter.items()
        },
        "flag_count": dict(flag_counter),
        "flag_rate": {k: (v / total if total else 0.0) for k, v in flag_counter.items()},
    }

    default_csv = output_json.parent / "error_taxonomy_per_example.csv"
    default_json = output_json.parent / "error_taxonomy_summary.json"

    out_csv = Path(args.out_csv).resolve() if args.out_csv else default_csv
    out_json = Path(args.out_json).resolve() if args.out_json else default_json

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if rows:
        keys = [
            "task",
            "example",
            "total_score",
            "gt_missing",
            "format_error",
            "missing_step",
            "order_error",
            "feasibility_issue",
            "hallucination",
            "primary_category",
            "missing_step_count",
            "hallucination_count",
            "order_violation_count",
            "feasibility_mismatch_count",
        ]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Saved] per-example csv: {out_csv}")
    print(f"[Saved] summary json:   {out_json}")
    print("\nPrimary category counts:")
    for k, v in sorted(primary_counter.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
