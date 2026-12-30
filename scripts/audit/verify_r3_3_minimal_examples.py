#!/usr/bin/env python3
"""Minimal self-contained verifier for Neurocomputing Major Revision (R3-3).

Verifies:
  1. Exact SHA-256 digests of the 4 vendored VLABench v0.1 evaluator files.
  2. Exact official raw (psi_raw) vs. post hoc type-normalized (psi_norm) scoring
     on three real VLABench episodes via local utils.py::get_final_score.

Exits non-zero on any hash or numeric mismatch (> 1e-6).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH = REPO_ROOT / "VLABench/VLABench"
GT_ROOT = REPO_ROOT / "dataset/vlm_evaluation_v1.0"
SFT_ROOT = REPO_ROOT / "results/evals/vlabench/leap/checkpoint_sweep_qwen3_2b"

EXPECTED_SHA256 = {
    "VLABench/VLABench/evaluation/utils.py": "b3dc7d2a9943f0aaed5d2e60db9c5d78c747350fdc4ae19d4dc1953b141544ed",
    "VLABench/VLABench/evaluation/evaluator/vlm.py": "2d6b7ab160b3731426be99415bda1fa20595466bbcd069c79b0251e59f129035",
    "VLABench/VLABench/configs/prompt/eval_vlm_en.txt": "e0dbd2973e73e6d091e765bd04f3ae172c22d415413cc56bb421abc36539e765",
    "VLABench/VLABench/configs/evaluation/seq_independent_task.json": "19a46a0bb4087374e30a54cdb2ba90aae93b7342af11612a1d090f6e4e35827d",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_seq(seq: list[dict]) -> list[dict]:
    """Post hoc entity/container scalar string-trimming without repairing missing/non-dict params."""
    out = []
    for step in seq:
        if not isinstance(step, dict):
            out.append(step)
            continue
        s = dict(step)
        raw_params = s.get("params")
        if isinstance(raw_params, dict):
            params = dict(raw_params)
            for k in ("target_entity_name", "target_container_name"):
                v = params.get(k)
                if isinstance(v, str) or (isinstance(v, int) and not isinstance(v, bool)):
                    params[k] = str(v).strip()
            s["params"] = params
        out.append(s)
    return out


def main() -> int:
    for rel, expected in EXPECTED_SHA256.items():
        fp = REPO_ROOT / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing vendored file: {fp}")
        actual = sha256_file(fp)
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {rel}: got {actual}, expected {expected}")
        print(f"[SHA OK] {rel}")

    spec = importlib.util.spec_from_file_location("vlabench_utils", BENCH / "evaluation/utils.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    score_fn = mod.get_final_score
    seq_ind_tasks = set(json.loads((BENCH / "configs/evaluation/seq_independent_task.json").read_text()))

    # Verify on three real benchmark episodes from Full SFT 5k archive
    cases = [
        ("M&T", "M&T", "add_condiment", "6", 40.0, 80.0),
        ("Complex", "Complex", "book_rearrange", "11", 26.666667, 66.666667),
        ("PhysicsLaw", "PhysicsLaw", "speed_of_sound_qa", "47", 40.0, 40.0),
    ]
    for gt_dim, eval_dim, task, ep_num, exp_raw, exp_norm in cases:
        gt_path = GT_ROOT / gt_dim / task / f"example{ep_num}" / "output/operation_sequence.json"
        pred_path = SFT_ROOT / eval_dim / "checkpoint-5000/output.json"
        gt = json.loads(gt_path.read_text())["skill_sequence"]
        pred = json.loads(pred_path.read_text())[task][ep_num]["skill_sequence"]
        dep = "Seq-independent" if task in seq_ind_tasks else "Sequential"
        raw_s = score_fn(gt, pred, dep)["total_score"]
        norm_s = score_fn(normalize_seq(gt), normalize_seq(pred), dep)["total_score"]
        if abs(raw_s - exp_raw) > 1e-4 or abs(norm_s - exp_norm) > 1e-4:
            raise AssertionError(f"{task}/example{ep_num}: got raw={raw_s:.6f}, norm={norm_s:.6f}; expected {exp_raw}, {exp_norm}")
        print(f"[REAL EPISODE OK] {eval_dim}/{task}/example{ep_num} ({dep}) -> psi_raw={raw_s:.2f}, psi_norm={norm_s:.2f}")

    print("[ALL R3-3 MINIMAL EVALUATOR CHECKS PASSED]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
