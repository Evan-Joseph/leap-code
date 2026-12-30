#!/usr/bin/env python3
"""
Evaluate open-loop robustness by perturbing predicted skill sequences.

This script does not rerun model inference. It re-scores perturbed plans using
VLABench's existing get_final_score to quantify degradation under disturbances.

Perturbation modes:
- drop_step
- swap_adjacent
- corrupt_target
- insert_hallucinated_step

Inputs:
  --output_json  Path to model output.json
  --data_path    Path to one dimension dataset root

Outputs:
  - per-example CSV (base score + perturbed score + delta)
  - summary JSON (mode-level degradation statistics)
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import random
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional

# Reuse official scoring logic
import os
import sys


def _setup_vlabench_import(repo_root: Path) -> None:
    vlabench_pkg_root = repo_root / "VLABench"
    vlabench_inner_root = vlabench_pkg_root / "VLABench"
    os.environ["VLABENCH_ROOT"] = str(vlabench_inner_root)
    sys.path.insert(0, str(vlabench_pkg_root))


def _load_get_final_score(repo_root: Path):
    """
    Load get_final_score directly from evaluation/utils.py to avoid importing
    the full VLABench package (which may require heavy optional deps).
    """
    utils_path = repo_root / "VLABench" / "VLABench" / "evaluation" / "utils.py"
    spec = importlib.util.spec_from_file_location("vlabench_eval_utils", utils_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load VLABench utils from {utils_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "get_final_score"):
        raise ImportError("get_final_score not found in VLABench evaluation utils")
    return module.get_final_score


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_skill_sequence(seq: Any) -> List[Dict[str, Any]]:
    """
    Defensive normalization for scorer compatibility.
    VLABench scorer assumes each step has a dict-like `params` field.
    """
    if not isinstance(seq, list):
        return []

    normalized: List[Dict[str, Any]] = []
    for step in seq:
        if not isinstance(step, dict):
            continue
        s = dict(step)
        if not isinstance(s.get("params"), dict):
            s["params"] = {}
        normalized.append(s)
    return normalized


def locate_gt(data_path: Path, task_name: str, example_id: str) -> Path:
    return data_path / task_name / f"example{example_id}" / "output" / "operation_sequence.json"


def dependency_for_task(task_name: str, seq_independent_tasks: List[str]) -> str:
    return "Seq-independent" if task_name in seq_independent_tasks else "Sequential"


def drop_step(seq: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    if len(seq) <= 1:
        return copy.deepcopy(seq)
    idx = rng.randrange(len(seq))
    out = copy.deepcopy(seq)
    del out[idx]
    return out


def swap_adjacent(seq: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    if len(seq) <= 1:
        return copy.deepcopy(seq)
    idx = rng.randrange(len(seq) - 1)
    out = copy.deepcopy(seq)
    out[idx], out[idx + 1] = out[idx + 1], out[idx]
    return out


def _corrupt_value(v: Any) -> Any:
    if v is None:
        return "99999"
    if isinstance(v, int):
        return v + 1000
    s = str(v)
    if s.isdigit():
        return str(int(s) + 1000)
    return s + "_corrupt"


def corrupt_target(seq: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    if not seq:
        return copy.deepcopy(seq)

    out = copy.deepcopy(seq)
    candidates = []
    for i, step in enumerate(out):
        params = step.get("params") or {}
        if "target_entity_name" in params or "target_container_name" in params:
            candidates.append(i)

    if not candidates:
        i = rng.randrange(len(out))
        out[i].setdefault("params", {})["target_entity_name"] = "99999"
        return out

    i = rng.choice(candidates)
    params = out[i].setdefault("params", {})

    if "target_entity_name" in params:
        params["target_entity_name"] = _corrupt_value(params.get("target_entity_name"))
    elif "target_container_name" in params:
        params["target_container_name"] = _corrupt_value(params.get("target_container_name"))
    else:
        params["target_entity_name"] = "99999"

    return out


def insert_hallucinated_step(seq: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    out = copy.deepcopy(seq)
    hallucinated = {
        "name": "twist",  # valid skill in some tasks but often mismatched contextually
        "params": {"target_entity_name": "99999"},
    }
    idx = rng.randrange(len(out) + 1)
    out.insert(idx, hallucinated)
    return out


def apply_perturbation(mode: str, seq: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    if mode == "drop_step":
        return drop_step(seq, rng)
    if mode == "swap_adjacent":
        return swap_adjacent(seq, rng)
    if mode == "corrupt_target":
        return corrupt_target(seq, rng)
    if mode == "insert_hallucinated_step":
        return insert_hallucinated_step(seq, rng)
    raise ValueError(f"Unknown perturbation mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze robustness under plan perturbations")
    parser.add_argument("--output_json", required=True, help="Path to model output.json")
    parser.add_argument("--data_path", required=True, help="Path to dataset dimension root")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["drop_step", "swap_adjacent", "corrupt_target", "insert_hallucinated_step"],
        help="Perturbation modes",
    )
    parser.add_argument("--trials", type=int, default=3, help="Trials per mode per sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out_csv", default=None, help="Output per-example csv path")
    parser.add_argument("--out_json", default=None, help="Output summary json path")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    _setup_vlabench_import(repo_root)

    get_final_score = _load_get_final_score(repo_root)

    output_json = Path(args.output_json)
    if not output_json.is_absolute():
        output_json = (repo_root / output_json).resolve()

    data_path = Path(args.data_path)
    if not data_path.is_absolute():
        data_path = (repo_root / data_path).resolve()

    if not output_json.exists():
        raise FileNotFoundError(f"output.json not found: {output_json}")
    if not data_path.exists():
        raise FileNotFoundError(f"data_path not found: {data_path}")

    seq_independent_cfg = repo_root / "VLABench" / "VLABench" / "configs" / "evaluation" / "seq_independent_task.json"
    seq_independent_tasks: List[str] = []
    if seq_independent_cfg.exists():
        seq_independent_tasks = list(load_json(seq_independent_cfg))

    payload = load_json(output_json)
    rng = random.Random(args.seed)

    per_example_rows: List[Dict[str, Any]] = []
    mode_deltas: Dict[str, List[float]] = {m: [] for m in args.modes}
    mode_drop_rate_acc: Dict[str, int] = {m: 0 for m in args.modes}
    valid_example_count = 0

    for task_name, examples in payload.items():
        if task_name == "benchmeatinfo" or not isinstance(examples, dict):
            continue

        dep = dependency_for_task(task_name, seq_independent_tasks)

        for ex_id, pred in examples.items():
            if not isinstance(pred, dict) or "format_error" in pred:
                continue

            pred_seq = normalize_skill_sequence(pred.get("skill_sequence", []))
            if not pred_seq:
                continue

            gt_path = locate_gt(data_path, task_name, str(ex_id))
            if not gt_path.exists():
                continue

            gt_seq = normalize_skill_sequence(load_json(gt_path).get("skill_sequence", []))
            if not gt_seq:
                continue

            base_score = float(get_final_score(gt_seq, pred_seq, dependency=dep)["total_score"])
            valid_example_count += 1

            row: Dict[str, Any] = {
                "task": task_name,
                "example": str(ex_id),
                "base_total_score": base_score,
            }

            for mode in args.modes:
                perturbed_scores: List[float] = []
                for _ in range(max(args.trials, 1)):
                    perturbed = apply_perturbation(mode, pred_seq, rng)
                    score = float(get_final_score(gt_seq, perturbed, dependency=dep)["total_score"])
                    perturbed_scores.append(score)

                perturbed_mean = mean(perturbed_scores)
                delta = perturbed_mean - base_score

                row[f"{mode}_score"] = perturbed_mean
                row[f"{mode}_delta"] = delta

                mode_deltas[mode].append(delta)
                if delta < 0:
                    mode_drop_rate_acc[mode] += 1

            per_example_rows.append(row)

    summary = {
        "output_json": str(output_json),
        "data_path": str(data_path),
        "modes": args.modes,
        "trials": args.trials,
        "seed": args.seed,
        "valid_examples": valid_example_count,
        "mode_summary": {},
    }

    for mode in args.modes:
        deltas = mode_deltas[mode]
        if deltas:
            summary["mode_summary"][mode] = {
                "mean_delta": mean(deltas),
                "std_delta": pstdev(deltas) if len(deltas) > 1 else 0.0,
                "drop_rate": mode_drop_rate_acc[mode] / len(deltas),
                "n": len(deltas),
            }
        else:
            summary["mode_summary"][mode] = {
                "mean_delta": None,
                "std_delta": None,
                "drop_rate": None,
                "n": 0,
            }

    default_csv = output_json.parent / "robustness_per_example.csv"
    default_json = output_json.parent / "robustness_summary.json"

    out_csv = Path(args.out_csv).resolve() if args.out_csv else default_csv
    out_json = Path(args.out_json).resolve() if args.out_json else default_json

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if per_example_rows:
        keys = list(per_example_rows[0].keys())
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in per_example_rows:
                writer.writerow(r)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Saved] per-example csv: {out_csv}")
    print(f"[Saved] summary json:   {out_json}")
    print("\nMode summary:")
    for mode in args.modes:
        item = summary["mode_summary"][mode]
        if item["n"] == 0:
            print(f"  - {mode}: n=0")
            continue
        print(
            f"  - {mode}: mean_delta={item['mean_delta']:.2f}, "
            f"std_delta={item['std_delta']:.2f}, drop_rate={item['drop_rate']:.2%}, n={item['n']}"
        )


if __name__ == "__main__":
    main()
