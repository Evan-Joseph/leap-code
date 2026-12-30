#!/usr/bin/env python3
"""Deterministic control dataset builder & validator for Neurocomputing 2026 Major Revision.

Builds three matched supervision controls from LOVE-Agibot-Beta JSONL splits
(`train_151230.jsonl` and `test_16812.jsonl`) while keeping `messages` byte-for-byte
identical and replacing only `target.steps`:

1. `clean_control`:
   Single-period task restatement `The high-level task is: <Task name>.`
   (strips any trailing period from `<Task name>` to prevent double-period artifacts).

2. `unnumbered_prose`:
   Removes step numbering prefixes (e.g. `1) `, `2) ` or `1. `, `2. `) and any
   newlines while preserving 100% of original step wording, joining clauses into a
   single continuous unnumbered prose paragraph. Verifies exact word-count match
   against original step bodies and zero residual numbering prefixes.

3. `shuffled_steps`:
   Fixed-seed (`seed=42` by default) non-identity permutation for multi-step
   records (>= 2 distinct steps). Preserves 100% of step multiset and word count,
   and renumbers cleanly (preserving the original `1) ...` format by default to
   isolate step order cleanly from numbering-delimiter drift; `--renumber-style dot`
   is also supported).

Default execution mode is `--dry-run` (computes full transformations and runs
strict invariant checks across all records without writing large JSONL files).
Pass `--write` to materialize all 6 JSONL files to `--out-dir`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_IN = REPO_ROOT / "data" / "train_151230.jsonl"
DEFAULT_TEST_IN = REPO_ROOT / "data" / "test_16812.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "neucom_controls"
DEFAULT_STATS_OUT = (
    REPO_ROOT
    / "results"
    / "audits"
    / "neucom_zero_gpu_revision_2026-12-24"
    / "control_datasets_dryrun_stats.json"
)

TASK_NAME_RE = re.compile(r"Task name:\s*(.+)")
STEP_PAREN_RE = re.compile(r"(?:^|\s+)(\d+)\)\s*")
STEP_DOT_RE = re.compile(r"(?:^|\s+)(\d+)\.\s+")
RESIDUAL_PREFIX_RE = re.compile(r"(?:^|\s)\d+[).]\s")


def extract_task_name(messages: list[dict[str, Any]]) -> str:
    """Extract `<Task name>` from the user text message block."""
    if not messages or not isinstance(messages[0], dict):
        raise ValueError("Invalid messages structure: missing first user message.")
    content = messages[0].get("content", [])
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text", "")
            m = TASK_NAME_RE.search(text)
            if m:
                return m.group(1).strip()
    raise ValueError("Unable to extract 'Task name:' from messages[0].content.")


def make_clean_control(task_name: str) -> str:
    """Build single-period task restatement without double periods."""
    cleaned = task_name.strip().rstrip(".")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        raise ValueError(f"Empty task name after stripping: {task_name!r}")
    out = f"The high-level task is: {cleaned}."
    if ".." in out:
        raise ValueError(f"Double-period artifact detected in clean_control: {out!r}")
    return out


def parse_numbered_steps(steps_text: str) -> tuple[list[str], str]:
    """Parse numbered steps supporting `1) ... 2) ...` and `1. ... 2. ...` formats.

    Returns (step_bodies, detected_style) where detected_style in {'paren', 'dot', 'empty', 'plain'}.
    """
    raw = steps_text.strip()
    if not raw:
        return [], "empty"

    # Primary format in LOVE-Agibot-Beta: `1) ... 2) ...`
    paren_parts = STEP_PAREN_RE.split(raw)
    if len(paren_parts) >= 3 and paren_parts[0].strip() == "":
        bodies = [
            re.sub(r"\s+", " ", paren_parts[i].replace("\r", " ").replace("\n", " ")).strip()
            for i in range(2, len(paren_parts), 2)
        ]
        return bodies, "paren"

    # Secondary format: `1. ... 2. ...` (single-line or multi-line)
    dot_parts = STEP_DOT_RE.split(raw)
    if len(dot_parts) >= 3 and dot_parts[0].strip() == "":
        bodies = [
            re.sub(r"\s+", " ", dot_parts[i].replace("\r", " ").replace("\n", " ")).strip()
            for i in range(2, len(dot_parts), 2)
        ]
        return bodies, "dot"

    # Fallback unnumbered text
    flat = re.sub(r"\s+", " ", raw.replace("\r", " ").replace("\n", " ")).strip()
    return [flat], "plain"


def make_unnumbered_prose(step_bodies: list[str]) -> str:
    """Join stripped step bodies into continuous unnumbered prose without altering words."""
    if not step_bodies:
        return ""
    return " ".join(s for s in step_bodies if s)


def make_shuffled_steps(
    step_bodies: list[str],
    rng: random.Random,
    style: str,
    renumber_style: str = "preserve",
) -> tuple[str, list[str], str]:
    """Deterministically shuffle multi-step list with guaranteed non-identity permutation.

    Returns (formatted_text, shuffled_bodies, status) where status is one of:
      - 'empty'
      - 'single_step'
      - 'all_identical_steps'
      - 'shuffled_non_identity'
    """
    n = len(step_bodies)
    if n == 0:
        return "", [], "empty"

    if renumber_style == "dot":
        delim = "."
    elif renumber_style == "paren":
        delim = ")"
    else:  # preserve
        delim = "." if style == "dot" else ")"

    if n == 1:
        formatted = f"1{delim} {step_bodies[0]}"
        return formatted, list(step_bodies), "single_step"

    if len(set(step_bodies)) < 2:
        formatted = " ".join(f"{i}{delim} {s}" for i, s in enumerate(step_bodies, 1))
        return formatted, list(step_bodies), "all_identical_steps"

    # Guaranteed non-identity permutation
    shuffled = list(step_bodies)
    for _ in range(32):
        rng.shuffle(shuffled)
        if shuffled != step_bodies:
            break
    if shuffled == step_bodies:
        # Deterministic fallback rotation if random draw collided 32 times (virtually impossible for n>=3,
        # deterministic for n=2): find first index differing from index 0 and swap.
        for j in range(1, n):
            if shuffled[j] != shuffled[0]:
                shuffled[0], shuffled[j] = shuffled[j], shuffled[0]
                break

    assert shuffled != step_bodies, "Failed to construct non-identity step permutation."
    formatted = " ".join(f"{i}{delim} {s}" for i, s in enumerate(shuffled, 1))
    return formatted, shuffled, "shuffled_non_identity"


def word_count(text: str) -> int:
    if not text:
        return 0
    return len(text.split())


def summarize_distribution(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0, "max": 0}
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 4),
        "median": round(float(statistics.median(values)), 4),
        "min": min(values),
        "max": max(values),
    }


def process_split(
    split_name: str,
    input_path: Path,
    out_dir: Path,
    seed: int,
    renumber_style: str,
    write_files: bool,
) -> dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")

    rng = random.Random(seed)
    writers: dict[str, Any] = {}
    out_paths: dict[str, str] = {}
    if write_files:
        out_dir.mkdir(parents=True, exist_ok=True)
        for variant in ("clean_control", "unnumbered_prose", "shuffled_steps"):
            p = out_dir / f"{split_name}_{variant}.jsonl"
            writers[variant] = p.open("w", encoding="utf-8")
            out_paths[variant] = str(p)

    # Counters and statistics
    total_records = 0
    messages_byte_identical_ok = 0
    anomalies = 0
    anomaly_samples: list[dict[str, Any]] = []

    style_counts: Counter[str] = Counter()
    shuffle_status_counts: Counter[str] = Counter()
    step_count_vals: list[int] = []

    wc_orig_raw: list[int] = []
    wc_orig_body: list[int] = []
    wc_clean: list[int] = []
    wc_prose: list[int] = []
    wc_shuffled_raw: list[int] = []
    wc_shuffled_body: list[int] = []

    clean_double_dot_count = 0
    prose_newline_count = 0
    prose_residual_prefix_count = 0
    prose_word_mismatch_count = 0
    shuffled_multiset_mismatch_count = 0
    shuffled_word_mismatch_count = 0
    shuffled_identity_violation_count = 0

    sample_previews: list[dict[str, Any]] = []
    hash_accum = {
        "clean_control": hashlib.sha256(),
        "unnumbered_prose": hashlib.sha256(),
        "shuffled_steps": hashlib.sha256(),
    }

    try:
        with input_path.open("r", encoding="utf-8") as fin:
            for line_no, raw_line in enumerate(fin, 1):
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                total_records += 1
                obj = json.loads(raw_line)
                orig_messages = obj["messages"]
                orig_messages_bytes = json.dumps(orig_messages, ensure_ascii=False).encode("utf-8")
                orig_steps = obj["target"]["steps"]

                try:
                    task_name = extract_task_name(orig_messages)
                    clean_text = make_clean_control(task_name)
                    step_bodies, style = parse_numbered_steps(orig_steps)
                    style_counts[style] += 1
                    step_count_vals.append(len(step_bodies))

                    prose_text = make_unnumbered_prose(step_bodies)
                    shuffled_text, shuffled_bodies, shuf_status = make_shuffled_steps(
                        step_bodies, rng=rng, style=style, renumber_style=renumber_style
                    )
                    shuffle_status_counts[shuf_status] += 1

                    # Invariant checks
                    if ".." in clean_text:
                        clean_double_dot_count += 1
                        anomalies += 1

                    if "\n" in prose_text or "\r" in prose_text:
                        prose_newline_count += 1
                        anomalies += 1

                    if RESIDUAL_PREFIX_RE.search(prose_text):
                        prose_residual_prefix_count += 1
                        anomalies += 1

                    body_wc = sum(word_count(s) for s in step_bodies)
                    p_wc = word_count(prose_text)
                    sb_wc = sum(word_count(s) for s in shuffled_bodies)

                    if p_wc != body_wc:
                        prose_word_mismatch_count += 1
                        anomalies += 1

                    if Counter(shuffled_bodies) != Counter(step_bodies):
                        shuffled_multiset_mismatch_count += 1
                        anomalies += 1

                    if sb_wc != body_wc:
                        shuffled_word_mismatch_count += 1
                        anomalies += 1

                    if shuf_status == "shuffled_non_identity" and shuffled_bodies == step_bodies:
                        shuffled_identity_violation_count += 1
                        anomalies += 1

                    wc_orig_raw.append(word_count(orig_steps))
                    wc_orig_body.append(body_wc)
                    wc_clean.append(word_count(clean_text))
                    wc_prose.append(p_wc)
                    wc_shuffled_raw.append(word_count(shuffled_text))
                    wc_shuffled_body.append(sb_wc)

                    variants_map = {
                        "clean_control": clean_text,
                        "unnumbered_prose": prose_text,
                        "shuffled_steps": shuffled_text,
                    }

                    # Verify messages byte-for-byte invariance & hash/write output records
                    all_msg_ok = True
                    for variant, new_steps in variants_map.items():
                        new_obj = {
                            "messages": orig_messages,
                            "target": {**obj["target"], "steps": new_steps},
                        }
                        if json.dumps(new_obj["messages"], ensure_ascii=False).encode("utf-8") != orig_messages_bytes:
                            all_msg_ok = False
                            anomalies += 1
                        serialized = json.dumps(new_obj, ensure_ascii=False)
                        hash_accum[variant].update(serialized.encode("utf-8"))
                        hash_accum[variant].update(b"\n")
                        if write_files:
                            writers[variant].write(serialized + "\n")

                    if all_msg_ok:
                        messages_byte_identical_ok += 1

                    if len(sample_previews) < 2 and len(step_bodies) >= 3:
                        sample_previews.append(
                            {
                                "line_no": line_no,
                                "task_name": task_name,
                                "orig_steps": orig_steps,
                                "clean_control": clean_text,
                                "unnumbered_prose": prose_text,
                                "shuffled_steps": shuffled_text,
                            }
                        )
                except Exception as exc:
                    anomalies += 1
                    if len(anomaly_samples) < 10:
                        anomaly_samples.append({"line_no": line_no, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        for fh in writers.values():
            fh.close()

    multi_step_total = (
        shuffle_status_counts["shuffled_non_identity"]
        + shuffle_status_counts["all_identical_steps"]
    )
    shufflable_total = shuffle_status_counts["shuffled_non_identity"]
    non_identity_rate_shufflable = (
        100.0 * (shufflable_total - shuffled_identity_violation_count) / shufflable_total
        if shufflable_total > 0
        else 100.0
    )
    non_identity_rate_all_multistep = (
        100.0 * (shufflable_total - shuffled_identity_violation_count) / multi_step_total
        if multi_step_total > 0
        else 100.0
    )

    return {
        "split": split_name,
        "input_path": str(input_path),
        "total_records": total_records,
        "messages_byte_identical_count": messages_byte_identical_ok,
        "messages_byte_identical_pct": round(100.0 * messages_byte_identical_ok / max(1, total_records), 6),
        "original_step_style_counts": dict(style_counts),
        "step_count_distribution": summarize_distribution(step_count_vals),
        "word_count_stats": {
            "orig_steps_raw_with_numbers": summarize_distribution(wc_orig_raw),
            "orig_steps_body_without_numbers": summarize_distribution(wc_orig_body),
            "clean_control": summarize_distribution(wc_clean),
            "unnumbered_prose": summarize_distribution(wc_prose),
            "shuffled_steps_raw_with_numbers": summarize_distribution(wc_shuffled_raw),
            "shuffled_steps_body_without_numbers": summarize_distribution(wc_shuffled_body),
        },
        "validation_checks": {
            "total_anomalies": anomalies,
            "anomaly_rate_pct": round(100.0 * anomalies / max(1, total_records), 6),
            "clean_control_double_period_count": clean_double_dot_count,
            "unnumbered_prose_newline_count": prose_newline_count,
            "unnumbered_prose_residual_prefix_count": prose_residual_prefix_count,
            "unnumbered_prose_word_mismatch_count": prose_word_mismatch_count,
            "shuffled_multiset_mismatch_count": shuffled_multiset_mismatch_count,
            "shuffled_word_mismatch_count": shuffled_word_mismatch_count,
            "shuffled_identity_violation_count": shuffled_identity_violation_count,
            "shuffle_status_counts": dict(shuffle_status_counts),
            "multi_step_total_records": multi_step_total,
            "multi_step_shufflable_distinct_records": shufflable_total,
            "shuffle_non_identity_rate_among_shufflable_pct": round(non_identity_rate_shufflable, 6),
            "shuffle_non_identity_rate_among_all_multistep_pct": round(non_identity_rate_all_multistep, 6),
        },
        "deterministic_sha256": {k: v.hexdigest() for k, v in hash_accum.items()},
        "written_files": out_paths,
        "anomaly_samples": anomaly_samples,
        "sample_previews": sample_previews,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-in", type=Path, default=DEFAULT_TRAIN_IN, help="Input train JSONL path")
    parser.add_argument("--test-in", type=Path, default=DEFAULT_TEST_IN, help="Input test JSONL path")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory when --write is used")
    parser.add_argument("--stats-out", type=Path, default=DEFAULT_STATS_OUT, help="Path to write JSON validation stats")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed for shuffled_steps")
    parser.add_argument(
        "--renumber-style",
        choices=["preserve", "paren", "dot"],
        default="preserve",
        help="Renumbering prefix style for shuffled_steps (default: preserve original `1) ...` format)",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Validate full splits without writing JSONL outputs (default)")
    mode_group.add_argument("--write", action="store_true", help="Write generated JSONL files to --out-dir")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    write_files = bool(args.write) and not bool(args.dry_run)

    train_stats = process_split(
        split_name="train_151230",
        input_path=args.train_in,
        out_dir=args.out_dir,
        seed=args.seed,
        renumber_style=args.renumber_style,
        write_files=write_files,
    )
    test_stats = process_split(
        split_name="test_16812",
        input_path=args.test_in,
        out_dir=args.out_dir,
        seed=args.seed,
        renumber_style=args.renumber_style,
        write_files=write_files,
    )

    total_anomalies = (
        train_stats["validation_checks"]["total_anomalies"]
        + test_stats["validation_checks"]["total_anomalies"]
    )
    summary = {
        "mode": "write" if write_files else "dry_run",
        "seed": args.seed,
        "renumber_style": args.renumber_style,
        "total_records_all_splits": train_stats["total_records"] + test_stats["total_records"],
        "total_anomalies_all_splits": total_anomalies,
        "zero_anomaly_pass": total_anomalies == 0,
        "splits": {
            "train": train_stats,
            "test": test_stats,
        },
    }

    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "mode": summary["mode"],
                "seed": summary["seed"],
                "renumber_style": summary["renumber_style"],
                "total_records_all_splits": summary["total_records_all_splits"],
                "total_anomalies_all_splits": summary["total_anomalies_all_splits"],
                "zero_anomaly_pass": summary["zero_anomaly_pass"],
                "stats_out": str(args.stats_out),
                "train_summary": {
                    "records": train_stats["total_records"],
                    "word_counts_median": {
                        k: v["median"] for k, v in train_stats["word_count_stats"].items()
                    },
                    "word_counts_mean": {
                        k: v["mean"] for k, v in train_stats["word_count_stats"].items()
                    },
                    "validation_checks": train_stats["validation_checks"],
                },
                "test_summary": {
                    "records": test_stats["total_records"],
                    "word_counts_median": {
                        k: v["median"] for k, v in test_stats["word_count_stats"].items()
                    },
                    "word_counts_mean": {
                        k: v["mean"] for k, v in test_stats["word_count_stats"].items()
                    },
                    "validation_checks": test_stats["validation_checks"],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    return 0 if total_anomalies == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
