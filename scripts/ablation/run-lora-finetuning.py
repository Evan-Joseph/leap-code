#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run-lora-finetuning.py

LoRA 参数高效微调脚本（消融实验版本）。

设计要点：
1. 数据格式适配：与全量微调脚本一致，将原始 JSONL 转换为符合 Qwen VL Processor 的对话格式。
2. 标签构造：仅对 assistant 回复文本对应的 token 位置赋值其 token id，其他填充 IGNORE_INDEX (-100)。
3. LoRA 参数高效训练：使用 PEFT 库的 LoRA 适配器，仅训练少量参数。
4. 支持多种 LoRA 配置：可调整 r、alpha、dropout 等超参数进行消融实验。
5. 可选裁剪：支持 --max_train_samples / --max_eval_samples 用于快速验证。
6. 兼容 BF16 / FP16、Gradient Checkpointing。

消融实验设计：
- 可对比不同 LoRA rank (r=8, 16, 32, 64)
- 可对比不同 target_modules 组合
- 可对比 LoRA vs 全量微调的性能差异
"""

import sys
import argparse
from pathlib import Path
from typing import Any, List

from rich import print as rich_print
from rich.panel import Panel

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'scripts' / 'training'))
from qwen_vl_common import (
    add_training_options, build_data, build_training_args_kwargs, load_model,
    resolve_training_paths, train_or_resume, training_callbacks,
)


LORA_PRESETS = {
    # 标准配置：适用于大多数场景
    "standard": {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    },
    # 轻量配置：最小化可训练参数
    "light": {
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
        "target_modules": ["q_proj", "v_proj"],
    },
    # 完整配置：覆盖更多层
    "full": {
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    },
    # 激进配置：高秩LoRA
    "aggressive": {
        "r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    },
}


TARGET_MODULE_ALIASES = {
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attn_mlp": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}


def resolve_target_modules(spec: str) -> List[str]:
    """解析 target_modules，支持快捷别名 attn / attn_mlp 或逗号分隔列表。"""
    key = spec.strip().lower()
    if key in TARGET_MODULE_ALIASES:
        return list(TARGET_MODULE_ALIASES[key])
    modules = [m.strip() for m in spec.split(",") if m.strip()]
    if not modules:
        raise ValueError(f"无效的 target_modules 配置: {spec!r}")
    return modules


def get_lora_config(preset: str = "standard", **overrides) -> Any:
    """根据预设获取 LoRA 配置，支持参数覆盖"""
    from peft import LoraConfig, TaskType

    if preset not in LORA_PRESETS:
        raise ValueError(f"未知的 LoRA 预设: {preset}，可用选项: {list(LORA_PRESETS.keys())}")

    config_dict = LORA_PRESETS[preset].copy()
    config_dict.update(overrides)

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=config_dict["r"],
        lora_alpha=config_dict["lora_alpha"],
        lora_dropout=config_dict["lora_dropout"],
        target_modules=config_dict["target_modules"],
        bias="none",
    )


def print_trainable_parameters(model):
    """打印可训练参数统计"""
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters")
    trainable_percent = 100 * trainable_params / all_param

    rich_print(Panel(
        f"[bold green]可训练参数: {trainable_params:,}[/bold green]\n"
        f"[bold blue]总参数: {all_param:,}[/bold blue]\n"
        f"[bold yellow]可训练比例: {trainable_percent:.4f}%[/bold yellow]",
        title="[bold magenta]LoRA 参数统计[/bold magenta]",
        border_style="green"
    ))

    return trainable_params, all_param, trainable_percent


# =============================
# 主函数
# =============================

def parse_args():
    parser = argparse.ArgumentParser(description='Qwen-VL LoRA 参数高效微调脚本（消融实验）')
    parser.add_argument('--model_name_or_path', type=str, required=True, help='本地已下载的预训练模型目录')
    parser.add_argument('--train_file', type=str, required=True, help='训练集 JSONL 文件路径')
    parser.add_argument('--val_file', type=str, required=False, help='验证集 JSONL 文件路径')
    parser.add_argument('--image_root', type=str, required=True, help='图片根目录')
    parser.add_argument('--output_dir', type=str, required=True, help='保存输出的目录')

    # LoRA 超参数
    parser.add_argument('--lora_preset', '--lora-preset', dest='lora_preset', type=str, default='standard',
                        choices=['standard', 'light', 'full', 'aggressive'],
                        help='LoRA 预设配置')
    parser.add_argument('--lora_r', '--lora-r', dest='lora_r', type=int, default=None, help='LoRA rank (覆盖预设)')
    parser.add_argument('--lora_alpha', '--lora-alpha', dest='lora_alpha', type=int, default=None, help='LoRA alpha (覆盖预设)')
    parser.add_argument('--lora_dropout', '--lora-dropout', dest='lora_dropout', type=float, default=None, help='LoRA dropout (覆盖预设)')
    parser.add_argument('--lora_target_modules', '--lora-target-modules', '--target-modules', '--target_modules',
                        dest='lora_target_modules', type=str, default=None,
                        help='LoRA target modules：支持快捷别名 attn / attn_mlp 或逗号分隔列表 (覆盖预设)')

    # 训练超参数
    parser.add_argument('--per_device_train_batch_size', type=int, default=2)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=2)
    parser.add_argument('--learning_rate', '--lr', dest='learning_rate', type=float, default=2e-4, help='LoRA 通常使用更高的学习率')
    parser.add_argument('--num_train_epochs', type=int, default=1)
    parser.add_argument('--max_steps', type=int, default=None)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4)
    parser.add_argument('--warmup_steps', type=int, default=100)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--save_steps', type=int, default=200)
    parser.add_argument('--save_total_limit', type=int, default=5)
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--gradient_checkpointing', action='store_true')
    parser.add_argument('--attn_implementation', type=str, default='sdpa',
                        choices=['flash_attention_2', 'sdpa', 'eager'])
    parser.add_argument('--eval_strategy', type=str, default=None,
                        choices=['no', 'epoch', 'steps', None])
    parser.add_argument('--eval_steps', type=int, default=50)

    parser.add_argument('--model_max_length', type=int, default=512)
    parser.add_argument('--image_tokens_min', type=int, default=256)
    parser.add_argument('--image_tokens_max', type=int, default=768)
    parser.add_argument('--video_tokens_min', type=int, default=256)
    parser.add_argument('--video_tokens_max', type=int, default=4096)
    parser.add_argument('--video_fps', type=float, default=2.0)
    parser.add_argument('--video_num_frames', type=int, default=None)
    parser.add_argument('--max_train_samples', type=int, default=None)
    parser.add_argument('--max_eval_samples', type=int, default=None)
    parser.add_argument('--num_workers', '--num-workers', dest='num_workers', type=int, default=4,
                        help='DataLoader 工作进程数（默认 4，避免 CPU 读图瓶颈）')
    parser.add_argument('--prefetch_factor', '--prefetch-factor', dest='prefetch_factor', type=int, default=2,
                        help='DataLoader 预取因子（默认 2，仅在 num_workers > 0 时生效）')
    parser.add_argument('--seed', type=int, default=42)

    # 从已有 LoRA checkpoint 恢复
    parser.add_argument('--resume_from_lora', type=str, default=None,
                        help='从已有 LoRA checkpoint 恢复训练')

    add_training_options(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    from transformers import AutoProcessor, AutoModelForImageTextToText, Trainer, TrainingArguments, set_seed
    from peft import get_peft_model, PeftModel

    resolve_training_paths(args, REPO_ROOT)
    set_seed(args.seed)

    rich_print("[bold blue]正在加载基础模型...[/bold blue]")

    model = load_model(AutoModelForImageTextToText, args)

    # 开启梯度检查点时，LoRA 需要开启此项以确保梯度流
    if args.gradient_checkpointing:
        model.enable_input_require_grads()


    # 构建 LoRA 配置
    rich_print(f"[bold blue]配置 LoRA 适配器 (预设: {args.lora_preset})...[/bold blue]")

    overrides = {}
    if args.lora_r is not None:
        overrides['r'] = args.lora_r
    if args.lora_alpha is not None:
        overrides['lora_alpha'] = args.lora_alpha
    if args.lora_dropout is not None:
        overrides['lora_dropout'] = args.lora_dropout
    if args.lora_target_modules is not None:
        overrides['target_modules'] = resolve_target_modules(args.lora_target_modules)

    lora_config = get_lora_config(args.lora_preset, **overrides)

    # 打印 LoRA 配置
    rich_print(Panel(
        f"[bold]r:[/bold] {lora_config.r}\n"
        f"[bold]alpha:[/bold] {lora_config.lora_alpha}\n"
        f"[bold]dropout:[/bold] {lora_config.lora_dropout}\n"
        f"[bold]target_modules:[/bold] {lora_config.target_modules}",
        title="[bold magenta]LoRA 配置[/bold magenta]",
        border_style="blue"
    ))

    # 应用 LoRA
    if args.resume_from_lora:
        rich_print(f"[bold yellow]从 LoRA checkpoint 恢复: {args.resume_from_lora}[/bold yellow]")
        model = PeftModel.from_pretrained(model, args.resume_from_lora, is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(model, lora_config)

    # 打印可训练参数统计
    print_trainable_parameters(model)

    processor = AutoProcessor.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    train_dataset, eval_dataset, collator, export_processor = build_data(args, processor)

    evaluation_strategy = args.eval_strategy or ('epoch' if args.val_file else 'no')
    training_args = TrainingArguments(**build_training_args_kwargs(args, evaluation_strategy))
    print(f"TrainingArguments: seed={training_args.seed}, data_seed={training_args.data_seed}", flush=True)
    assert training_args.seed == args.seed and training_args.data_seed == args.seed

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=training_callbacks(args, export_processor),
    )

    train_or_resume(trainer, args)

    if eval_dataset is not None:
        trainer.evaluate()

    # 保存最终 LoRA 适配器
    trainer.save_model(args.output_dir)
    if training_args.should_save:
        export_processor.save_pretrained(args.output_dir)

    rich_print(f'[bold green]LoRA 训练完成: 适配器已保存到 {args.output_dir}[/bold green]')


if __name__ == '__main__':
    main()
