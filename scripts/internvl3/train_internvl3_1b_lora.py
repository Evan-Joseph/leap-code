#!/usr/bin/env python3
"""
Train InternVL3-1B-hf with LoRA/QLoRA on a single GPU (A10-friendly).

This script is intentionally isolated from existing Qwen training assets.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


IGNORE_INDEX = -100
VISION_KEYS = ["pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"]


def _abs(repo_root: Path, p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (repo_root / pp).resolve()


def _extract_sample(record: Dict[str, Any]) -> Tuple[str, str, str]:
    # LEAP format: {"messages":[...], "target":{"steps": "..."}}
    if "messages" in record and "target" in record:
        msgs = record["messages"]
        target = record["target"]
        if not isinstance(msgs, list) or not msgs:
            raise ValueError("invalid messages")
        if not isinstance(target, dict) or "steps" not in target:
            raise ValueError("invalid target")

        image_path = None
        text_chunks: List[str] = []
        for blk in msgs[0].get("content", []):
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "image" and image_path is None:
                image_path = str(blk.get("image", "")).strip()
            elif blk.get("type") == "text":
                text_chunks.append(str(blk.get("text", "")).strip())

        if not image_path:
            raise ValueError("missing image in messages")
        answer = str(target.get("steps", "")).strip()
        if not answer:
            raise ValueError("empty target.steps")
        prompt = "\n".join([x for x in text_chunks if x]).strip()
        return image_path, prompt, answer

    # InternVL chat format: {"image": ..., "conversations":[{"from":"human"},{"from":"gpt"}]}
    if "image" in record and "conversations" in record:
        image_path = str(record.get("image", "")).strip()
        convs = record.get("conversations", [])
        if not image_path or not isinstance(convs, list) or len(convs) < 2:
            raise ValueError("invalid internvl chat record")
        prompt = str(convs[0].get("value", "")).strip()
        answer = str(convs[1].get("value", "")).strip()
        if prompt.startswith("<image>"):
            prompt = prompt[len("<image>") :].lstrip()
        if not answer:
            raise ValueError("empty gpt value")
        return image_path, prompt, answer

    raise ValueError("unsupported record schema")


def _maybe_override_image_size(processor: Any, image_tokens_min: int, image_tokens_max: int) -> None:
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        return

    size = getattr(image_processor, "size", None)
    if not isinstance(size, dict):
        return

    # Only apply to processors that explicitly support shortest/longest-edge style sizing.
    # InternVL3-1B currently uses GotOcr2ImageProcessorFast (height/width), which should keep defaults.
    if "shortest_edge" in size and "longest_edge" in size:
        image_processor.size = {
            "shortest_edge": int(image_tokens_min),
            "longest_edge": int(image_tokens_max),
        }


class InternVLCompletionDataset(Dataset):
    def __init__(
        self,
        file_path: Path,
        processor: Any,
        tokenizer: Any,
        image_root: Path,
        model_max_length: int,
        max_samples: Optional[int] = None,
        image_tokens_min: int = 256,
        image_tokens_max: int = 768,
    ) -> None:
        self.processor = processor
        self.tokenizer = tokenizer
        self.image_root = image_root
        self.model_max_length = model_max_length
        self.samples: List[Dict[str, str]] = []
        self.skipped_invalid = 0
        self.skipped_json = 0

        _maybe_override_image_size(
            processor=self.processor,
            image_tokens_min=image_tokens_min,
            image_tokens_max=image_tokens_max,
        )

        with file_path.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    self.skipped_json += 1
                    if self.skipped_json <= 3:
                        print(f"[Data][SkipJSON] line={lineno}")
                    continue

                try:
                    image, prompt, answer = _extract_sample(rec)
                except ValueError as exc:
                    self.skipped_invalid += 1
                    if self.skipped_invalid <= 3:
                        print(f"[Data][SkipInvalid] line={lineno} reason={exc}")
                    continue

                self.samples.append({"image": image, "prompt": prompt, "answer": answer})
                if max_samples is not None and len(self.samples) >= max_samples:
                    break

        if not self.samples:
            raise ValueError(
                f"No valid training samples loaded from {file_path}. "
                f"skipped_invalid={self.skipped_invalid} skipped_json={self.skipped_json}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_image(self, image_path: str) -> str:
        p = Path(image_path)
        if p.is_absolute():
            return str(p)
        return str((self.image_root / p).resolve())

    @staticmethod
    def _find_last_subseq(seq: List[int], subseq: List[int]) -> int:
        if not subseq or len(subseq) > len(seq):
            return -1
        start = -1
        n, m = len(seq), len(subseq)
        for i in range(n - m + 1):
            if seq[i : i + m] == subseq:
                start = i
        return start

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image_abs = self._resolve_image(sample["image"])
        if not Path(image_abs).exists():
            raise FileNotFoundError(f"Image not found: {image_abs}")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_abs},
                    {"type": "text", "text": sample["prompt"]},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample["answer"]}],
            },
        ]

        processed = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            truncation=False,
            add_generation_prompt=False,
        )

        input_ids = processed["input_ids"]
        if input_ids.dim() == 2:
            input_ids = input_ids[0]

        labels = torch.full_like(input_ids, IGNORE_INDEX)
        answer_ids = self.tokenizer.encode(sample["answer"], add_special_tokens=False)
        start = self._find_last_subseq(input_ids.tolist(), answer_ids)
        if start >= 0:
            end = start + len(answer_ids)
            labels[start:end] = input_ids[start:end]
        else:
            # Conservative fallback for unexpected template changes.
            labels = input_ids.clone()

        item: Dict[str, Any] = {
            "input_ids": input_ids,
            "labels": labels,
        }
        if "attention_mask" in processed and processed["attention_mask"] is not None:
            am = processed["attention_mask"]
            item["attention_mask"] = am[0] if am.dim() == 2 else am

        for k in VISION_KEYS:
            if k in processed and processed[k] is not None:
                v = processed[k]
                if isinstance(v, list):
                    item[k] = v[0]
                elif (
                    isinstance(v, torch.Tensor)
                    and v.dim() > 0
                    and v.size(0) == 1
                    and k not in {"image_grid_thw", "video_grid_thw"}
                ):
                    item[k] = v[0]
                else:
                    item[k] = v

        return item


class DataCollatorForInternVL:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def _pad_1d(self, seqs: List[torch.Tensor], pad_value: int) -> torch.Tensor:
        max_len = max(s.size(0) for s in seqs)
        out = []
        for s in seqs:
            if s.size(0) < max_len:
                s = torch.cat(
                    [s, torch.full((max_len - s.size(0),), pad_value, dtype=s.dtype)],
                    dim=0,
                )
            out.append(s)
        return torch.stack(out, dim=0)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        input_ids = self._pad_1d([x["input_ids"] for x in batch], pad_token_id)
        labels = self._pad_1d([x["labels"] for x in batch], IGNORE_INDEX)
        attention_mask = (input_ids != pad_token_id).long()

        out: Dict[str, Any] = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }
        for k in VISION_KEYS:
            vals = [x[k] for x in batch if k in x]
            if not vals:
                continue
            if isinstance(vals[0], torch.Tensor):
                out[k] = torch.cat(vals, dim=0)
            else:
                out[k] = vals
        return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="InternVL3-1B LoRA/QLoRA training script")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--image_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=7000)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    # <= 0 means unlimited checkpoint retention (no rotation delete).
    parser.add_argument("--save_total_limit", type=int, default=0)
    parser.add_argument("--model_max_length", type=int, default=4096)
    parser.add_argument("--image_tokens_min", type=int, default=256)
    parser.add_argument("--image_tokens_max", type=int, default=768)
    parser.add_argument("--attn_implementation", type=str, default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=2)
    parser.add_argument("--dataloader_prefetch_factor", type=int, default=2)
    parser.add_argument("--dataloader_persistent_workers", action="store_true")
    parser.add_argument("--no_dataloader_pin_memory", action="store_true")
    parser.add_argument("--dataloader_drop_last", action="store_true")
    parser.add_argument("--disable_tqdm", action="store_true")
    parser.add_argument("--no_tf32", action="store_true")
    parser.add_argument("--torch_compile", action="store_true")
    parser.add_argument("--torch_compile_mode", type=str, default="max-autotune")
    parser.add_argument(
        "--ddp_find_unused_parameters",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
    )
    parser.add_argument("--ddp_timeout_seconds", type=int, default=600)

    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj",
        help="Comma-separated module names",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default="auto",
        help="Checkpoint path or 'auto'/'none'",
    )

    return parser.parse_args()


def _auto_resume(output_dir: Path) -> Optional[str]:
    ckpts = glob.glob(str(output_dir / "checkpoint-*"))
    if not ckpts:
        return None
    pairs = []
    for c in ckpts:
        base = os.path.basename(c)
        try:
            step = int(base.replace("checkpoint-", ""))
            pairs.append((step, c))
        except ValueError:
            continue
    if not pairs:
        return None
    pairs.sort(key=lambda x: x[0], reverse=True)
    return pairs[0][1]


def main() -> None:
    args = parse_args()
    if args.save_total_limit is not None and args.save_total_limit <= 0:
        args.save_total_limit = None
    repo_root = Path(__file__).resolve().parents[2]
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    model_name_or_path = _abs(repo_root, args.model_name_or_path)
    train_file = _abs(repo_root, args.train_file)
    image_root = _abs(repo_root, args.image_root)
    output_dir = _abs(repo_root, args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if torch.cuda.is_available():
        if local_rank >= 0:
            torch.cuda.set_device(local_rank)
        # Ampere/Ada cards can often gain throughput from TF32 without affecting bf16/fp16 paths.
        use_tf32 = not args.no_tf32
        torch.backends.cuda.matmul.allow_tf32 = use_tf32
        torch.backends.cudnn.allow_tf32 = use_tf32

    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float16)
    quant_config = None
    device_map = None
    if world_size > 1 and local_rank >= 0:
        # Keep one full model replica per rank on its local GPU for stable DDP behavior.
        device_map = {"": local_rank}
    if args.use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        if local_rank < 0:
            device_map = "auto"

    model = AutoModelForImageTextToText.from_pretrained(
        str(model_name_or_path),
        torch_dtype=dtype,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
        quantization_config=quant_config,
        device_map=device_map,
    )
    if args.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)

    if hasattr(model, "config"):
        model.config.use_cache = False

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    total_tensors = sum(1 for _ in model.parameters())
    trainable_tensors = sum(1 for p in model.parameters() if p.requires_grad)
    print(
        f"[Model] rank={local_rank} world_size={world_size} "
        f"param_tensors={total_tensors} trainable_tensors={trainable_tensors}"
    )
    if args.torch_compile and not args.use_4bit and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode=args.torch_compile_mode)
            print(f"[Compile] enabled mode={args.torch_compile_mode}")
        except Exception as exc:
            print(f"[Compile] skipped due to error: {exc}")

    processor = AutoProcessor.from_pretrained(str(model_name_or_path), trust_remote_code=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.model_max_length = args.model_max_length

    train_dataset = InternVLCompletionDataset(
        file_path=train_file,
        processor=processor,
        tokenizer=tokenizer,
        image_root=image_root,
        model_max_length=args.model_max_length,
        max_samples=args.max_train_samples,
        image_tokens_min=args.image_tokens_min,
        image_tokens_max=args.image_tokens_max,
    )
    print(
        f"[Data] samples={len(train_dataset)} workers={args.dataloader_num_workers} "
        f"prefetch={args.dataloader_prefetch_factor} pin_memory={not args.no_dataloader_pin_memory} "
        f"persistent_workers={args.dataloader_persistent_workers} "
        f"skipped_invalid={getattr(train_dataset, 'skipped_invalid', 0)} "
        f"skipped_json={getattr(train_dataset, 'skipped_json', 0)}"
    )
    cuda_name = torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
    print(
        f"[Runtime] world_size={world_size} local_rank={local_rank} "
        f"use_4bit={args.use_4bit} bf16={args.bf16} fp16={args.fp16} "
        f"grad_ckpt={args.gradient_checkpointing} device={cuda_name}"
    )

    collator = DataCollatorForInternVL(tokenizer)
    optim = "paged_adamw_8bit" if args.use_4bit else "adamw_torch"

    training_kwargs: Dict[str, Any] = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=max(0, args.dataloader_num_workers),
        dataloader_pin_memory=not args.no_dataloader_pin_memory,
        optim=optim,
        logging_strategy="steps",
        save_strategy="steps",
        logging_first_step=True,
        disable_tqdm=args.disable_tqdm,
    )
    ta_fields = getattr(TrainingArguments, "__dataclass_fields__", {})
    if args.dataloader_num_workers > 0:
        if "dataloader_prefetch_factor" in ta_fields:
            training_kwargs["dataloader_prefetch_factor"] = args.dataloader_prefetch_factor
        if "dataloader_persistent_workers" in ta_fields:
            training_kwargs["dataloader_persistent_workers"] = args.dataloader_persistent_workers
    if "dataloader_drop_last" in ta_fields:
        training_kwargs["dataloader_drop_last"] = args.dataloader_drop_last
    if world_size > 1 and "ddp_find_unused_parameters" in ta_fields:
        if args.ddp_find_unused_parameters == "auto":
            training_kwargs["ddp_find_unused_parameters"] = False
        elif args.ddp_find_unused_parameters == "true":
            training_kwargs["ddp_find_unused_parameters"] = True
        else:
            training_kwargs["ddp_find_unused_parameters"] = False
    if world_size > 1 and "ddp_timeout" in ta_fields:
        training_kwargs["ddp_timeout"] = args.ddp_timeout_seconds

    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
    )

    resume = None
    resume_arg = args.resume_from_checkpoint.lower()
    if resume_arg == "auto":
        resume = _auto_resume(output_dir)
    elif resume_arg != "none":
        resume = args.resume_from_checkpoint
    if resume:
        print(f"[Resume] {resume}")

    trainer.train(resume_from_checkpoint=resume)
    model.save_pretrained(str(output_dir))
    processor.save_pretrained(str(output_dir))
    print(f"[Saved] LoRA adapter + processor: {output_dir}")


if __name__ == "__main__":
    main()
