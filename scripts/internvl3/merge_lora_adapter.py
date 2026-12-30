#!/usr/bin/env python3
"""
Merge a LoRA adapter into InternVL3-1B-hf base model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


def _abs(repo_root: Path, p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (repo_root / pp).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base InternVL model")
    parser.add_argument("--base_model_path", required=True)
    parser.add_argument("--lora_path", required=True, help="Adapter dir or checkpoint-* dir")
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--bf16", action="store_true", help="Load base model in bfloat16")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    base_model_path = _abs(repo_root, args.base_model_path)
    lora_path = _abs(repo_root, args.lora_path)
    output_path = _abs(repo_root, args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    base_model = AutoModelForImageTextToText.from_pretrained(
        str(base_model_path),
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, str(lora_path))
    model = model.merge_and_unload()
    model.save_pretrained(str(output_path), safe_serialization=True)

    processor = AutoProcessor.from_pretrained(str(base_model_path), trust_remote_code=True)
    processor.save_pretrained(str(output_path))

    print(f"[Saved] merged model: {output_path}")


if __name__ == "__main__":
    main()

