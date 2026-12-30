#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Full Qwen-VL SFT on messages + target.steps with response-only labels."""

import os
import sys
import json
import argparse
from pathlib import Path
import glob
import hashlib

import torch
from rich import print as rich_print

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'scripts' / 'training'))
from qwen_vl_common import (
    add_training_options, build_data, build_training_args_kwargs, load_model,
    resolve_training_paths, train_or_resume, training_callbacks,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Qwen-VL 全量参数微调脚本')
    parser.add_argument('--model_name_or_path', type=str, required=True, help='本地已下载的预训练模型目录')
    parser.add_argument('--train_file', type=str, required=True, help='训练集 JSONL 文件路径')
    parser.add_argument('--val_file', type=str, required=False, help='验证集 JSONL 文件路径')
    parser.add_argument('--image_root', type=str, required=True, help='图片根目录（与JSON中相对路径拼接）')
    parser.add_argument('--output_dir', type=str, required=True, help='保存输出的目录')

    # 训练超参数
    parser.add_argument('--per_device_train_batch_size', type=int, default=1)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--num_train_epochs', type=int, default=1)
    parser.add_argument('--max_steps', type=int, default=None, help='若设置则覆盖 epoch 训练步数，进行固定步数训练')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--warmup_steps', type=int, default=0)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--save_steps', type=int, default=200)
    parser.add_argument('--save_total_limit', type=int, default=3)
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--gradient_checkpointing', action='store_true')
    parser.add_argument('--deepspeed', type=str, default=None, help='DeepSpeed配置JSON文件路径')
    parser.add_argument('--attn_implementation', type=str, default='sdpa', choices=['flash_attention_2', 'sdpa', 'eager'])
    parser.add_argument('--eval_strategy', type=str, default=None, choices=['no', 'epoch', 'steps', None], help='评估策略；默认根据是否提供验证集自动选择')
    parser.add_argument('--eval_steps', type=int, default=50, help='当 eval_strategy=steps 时的评估步数')

    parser.add_argument('--model_max_length', type=int, default=512)
    # 视觉 token 预算控制（单位：视觉token数，内部会乘以32*32转为像素预算）
    parser.add_argument('--image_tokens_min', type=int, default=256)
    parser.add_argument('--image_tokens_max', type=int, default=768)
    parser.add_argument('--video_tokens_min', type=int, default=256)
    parser.add_argument('--video_tokens_max', type=int, default=4096)
    parser.add_argument('--video_fps', type=float, default=2.0)
    parser.add_argument('--video_num_frames', type=int, default=None)
    parser.add_argument('--max_train_samples', type=int, default=None, help='调试/烟囱测试：限制训练样本数')
    parser.add_argument('--max_eval_samples', type=int, default=None, help='调试/烟囱测试：限制验证样本数')
    parser.add_argument('--num_workers', '--num-workers', dest='num_workers', type=int, default=4,
                        help='DataLoader 工作进程数（默认 4，避免 CPU 读图瓶颈）')
    parser.add_argument('--prefetch_factor', '--prefetch-factor', dest='prefetch_factor', type=int, default=2,
                        help='DataLoader 预取因子（默认 2，仅在 num_workers > 0 时生效）')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--smoke-test', dest='smoke_test', action='store_true',
                        help='Record first CUDA batch and peak memory; do not save weights')
    add_training_options(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    from transformers import AutoProcessor, AutoModelForImageTextToText, Trainer, TrainingArguments, set_seed

    resolve_training_paths(args, REPO_ROOT)
    set_seed(args.seed)

    rich_print("[bold blue]正在加载模型和处理器...[/bold blue]")
    # 加载模型/处理器（与官方README一致的精简方式）
    # 说明：使用 AutoModelForImageTextToText + trust_remote_code=True，避免特定 transformers 版本缺少专用类导致的 ImportError。
    # dtype 策略：若未显式指定 fp16/bf16，则采用 "auto"，让HF根据权重与设备自动选择；训练场景不设置 device_map（由Trainer/Accelerate管理）。
    model = load_model(AutoModelForImageTextToText, args)

    # 全量参数训练：确保全部参数可训练
    for p in model.parameters():
        p.requires_grad = True

    processor = AutoProcessor.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    train_dataset, eval_dataset, collator, export_processor = build_data(args, processor)

    evaluation_strategy = args.eval_strategy or ('epoch' if args.val_file else 'no')
    training_args = TrainingArguments(**build_training_args_kwargs(args, evaluation_strategy))
    print(f"TrainingArguments: seed={training_args.seed}, data_seed={training_args.data_seed}", flush=True)
    assert training_args.seed == args.seed and training_args.data_seed == args.seed

    trainer_class = Trainer
    if args.smoke_test:
        if training_args.device.type != "cuda" or training_args.n_gpu != 1 or training_args.world_size != 1:
            raise RuntimeError("The Full SFT smoke test requires exactly one visible CUDA GPU.")
        if args.max_steps is None or args.max_steps <= 0 or args.logging_steps != 1:
            raise ValueError("Smoke test requires positive max_steps and logging_steps=1.")
        if glob.glob(os.path.join(args.output_dir, "checkpoint-*")):
            raise ValueError("Use a fresh output directory for the smoke test.")

        class SmokeTrainer(Trainer):
            first_batch_sha256 = None

            def compute_loss(self, model, inputs, *loss_args, **loss_kwargs):
                if self.first_batch_sha256 is None:
                    digest = hashlib.sha256()
                    for key in ("input_ids", "labels", "pixel_values"):
                        tensor = inputs[key].detach().contiguous().cpu()
                        digest.update(f"{key}:{tensor.shape}:{tensor.dtype}".encode())
                        digest.update(tensor.view(torch.uint8).numpy().tobytes())
                    self.first_batch_sha256 = digest.hexdigest()
                return super().compute_loss(model, inputs, *loss_args, **loss_kwargs)

        trainer_class = SmokeTrainer

    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=training_callbacks(args, export_processor),
    )

    if args.smoke_test:
        torch.cuda.reset_peak_memory_stats(training_args.device)
    train_or_resume(trainer, args)
    if args.smoke_test:
        device = training_args.device
        torch.cuda.synchronize(device)
        mib = 1024 ** 2
        report = {
            "seed": training_args.seed,
            "data_seed": training_args.data_seed,
            "first_batch_sha256": trainer.first_batch_sha256,
            "losses": [item["loss"] for item in trainer.state.log_history if "loss" in item],
            "max_memory_allocated_mb": torch.cuda.max_memory_allocated(device) / mib,
            "max_memory_reserved_mb": torch.cuda.max_memory_reserved(device) / mib,
            "total_memory_mb": torch.cuda.get_device_properties(device).total_memory / mib,
        }
        with open(Path(args.output_dir) / "smoke_metrics.json", "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"Smoke metrics: {report}", flush=True)
        return
    if eval_dataset is not None:
        trainer.evaluate()

    # 保存最终模型与处理器
    trainer.save_model(args.output_dir)
    if training_args.should_save:
        export_processor.save_pretrained(args.output_dir)

    rich_print(f'[bold green]训练完成: 模型与处理器已保存到 {args.output_dir}[/bold green]')


if __name__ == '__main__':
    main()
