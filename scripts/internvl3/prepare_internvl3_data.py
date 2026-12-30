#!/usr/bin/env python3
"""
Convert LEAP JSONL samples into InternVL chat fine-tuning format.

Input supported:
1) LEAP format (messages + target.steps)
2) InternVL chat format (image + conversations)

Output:
- <output_dir>/<dataset_name>/<split>.jsonl
- <output_dir>/<dataset_name>/meta.json
- <output_dir>/<dataset_name>/prepare_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no}: {exc}") from exc


def _normalize_human_text(text: str) -> str:
    text = text.strip()
    if text.startswith("<image>"):
        text = text[len("<image>") :].lstrip()
    return text


def _extract_from_leap(record: Dict[str, Any]) -> Tuple[str, str, str]:
    msgs = record.get("messages")
    target = record.get("target")
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("missing messages")
    if not isinstance(target, dict):
        raise ValueError("missing target")

    user = msgs[0]
    content = user.get("content", [])
    if not isinstance(content, list):
        raise ValueError("messages[0].content is not list")

    image_path: Optional[str] = None
    text_chunks = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "image" and image_path is None:
            image_path = str(block.get("image", "")).strip()
        elif block.get("type") == "text":
            text_chunks.append(str(block.get("text", "")).strip())

    if not image_path:
        raise ValueError("no image path found in LEAP sample")

    steps = target.get("steps")
    if not isinstance(steps, str) or not steps.strip():
        raise ValueError("missing target.steps")

    human_text = "\n".join([t for t in text_chunks if t]).strip()
    return image_path, human_text, steps.strip()


def _extract_from_internvl_chat(record: Dict[str, Any]) -> Tuple[str, str, str]:
    image_path = str(record.get("image", "")).strip()
    convs = record.get("conversations", [])
    if not image_path:
        raise ValueError("missing image")
    if not isinstance(convs, list) or len(convs) < 2:
        raise ValueError("invalid conversations")

    human = str(convs[0].get("value", "")).strip()
    gpt = str(convs[1].get("value", "")).strip()
    if not human or not gpt:
        raise ValueError("empty human/gpt in conversations")

    return image_path, _normalize_human_text(human), gpt


def _parse_record(record: Dict[str, Any]) -> Tuple[str, str, str]:
    if "messages" in record and "target" in record:
        return _extract_from_leap(record)
    if "image" in record and "conversations" in record:
        return _extract_from_internvl_chat(record)
    raise ValueError("unsupported sample schema")


def _make_abs(root: Path, maybe_rel: str) -> Path:
    p = Path(maybe_rel)
    if p.is_absolute():
        return p
    return (root / p).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare InternVL JSONL/meta from LEAP JSONL")
    parser.add_argument("--input_jsonl", required=True, help="Source JSONL path")
    parser.add_argument(
        "--output_dir",
        default="data/internvl3",
        help="Output root directory, default: data/internvl3",
    )
    parser.add_argument(
        "--dataset_name",
        default="leap_agibot_train",
        help="Dataset folder name under output_dir",
    )
    parser.add_argument("--split", default="train", help="Output split name, default: train")
    parser.add_argument(
        "--image_root",
        default=".",
        help="Root path to resolve relative image paths in input JSONL",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional max samples for quick smoke test",
    )
    parser.add_argument(
        "--skip_missing_image",
        action="store_true",
        help="Skip sample if image file is missing",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]

    input_jsonl = Path(args.input_jsonl)
    if not input_jsonl.is_absolute():
        input_jsonl = (repo_root / input_jsonl).resolve()

    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = (repo_root / output_root).resolve()

    image_root = Path(args.image_root)
    if not image_root.is_absolute():
        image_root = (repo_root / image_root).resolve()

    dataset_dir = output_root / args.dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = dataset_dir / f"{args.split}.jsonl"
    out_meta = dataset_dir / "meta.json"
    out_report = dataset_dir / "prepare_report.json"

    total = 0
    kept = 0
    skipped_parse = 0
    skipped_missing_image = 0

    with out_jsonl.open("w", encoding="utf-8") as wf:
        for line_no, rec in _read_jsonl(input_jsonl):
            if args.max_samples is not None and total >= args.max_samples:
                break
            total += 1
            try:
                image_path, human, gpt = _parse_record(rec)
            except Exception:
                skipped_parse += 1
                continue

            abs_image = _make_abs(image_root, image_path)
            if not abs_image.exists():
                if args.skip_missing_image:
                    skipped_missing_image += 1
                    continue
                raise FileNotFoundError(
                    f"Image not found at line {line_no}: {abs_image}. "
                    "Use --skip_missing_image to skip."
                )

            # Keep image path relative to image_root in annotation
            rel_image = abs_image.relative_to(image_root).as_posix()
            sample = {
                "id": f"{args.split}_{kept:08d}",
                "image": rel_image,
                "conversations": [
                    {"from": "human", "value": f"<image>\n{_normalize_human_text(human)}"},
                    {"from": "gpt", "value": gpt.strip()},
                ],
            }
            wf.write(json.dumps(sample, ensure_ascii=False) + "\n")
            kept += 1

    meta = {
        args.dataset_name: {
            "root": str(image_root),
            "annotation": out_jsonl.name,
            "data_augment": False,
            "repeat_time": 1,
        }
    }
    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "input_jsonl": str(input_jsonl),
        "output_jsonl": str(out_jsonl),
        "meta_json": str(out_meta),
        "image_root": str(image_root),
        "total_seen": total,
        "kept": kept,
        "skipped_parse": skipped_parse,
        "skipped_missing_image": skipped_missing_image,
    }
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
