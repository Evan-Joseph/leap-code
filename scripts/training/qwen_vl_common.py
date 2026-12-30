"""Shared Qwen-VL response-only training and checkpoint policy."""
import argparse
import inspect
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint

IGNORE_INDEX = -100
VISION_KEYS = ('pixel_values', 'image_grid_thw', 'pixel_values_videos', 'video_grid_thw')


class SaveProcessorCallback(TrainerCallback):
    def __init__(self, processor=None):
        self.processor = processor

    def on_save(self, args, state, control, **kwargs):
        # Trainer saves model/PEFT weights. Only the writer saves metadata.
        if self.processor is not None and args.should_save:
            self.processor.save_pretrained(Path(args.output_dir) / f'checkpoint-{state.global_step}')


class StopAfterStepsCallback(SaveProcessorCallback):
    def __init__(self, stop_after_steps: int, processor=None, peft_model=None):
        super().__init__(processor)
        if stop_after_steps < 1:
            raise ValueError('stop_after_steps must be positive')
        self.stop_after_steps = stop_after_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.stop_after_steps:
            control.should_save = True
            control.should_training_stop = True
        return control

    def on_train_begin(self, args, state, control, **kwargs):
        if state.max_steps < self.stop_after_steps:
            raise ValueError(f'Scheduler ends at {state.max_steps}, before stop_after_steps={self.stop_after_steps}')


def training_callbacks(args, processor):
    if getattr(args, 'smoke_test', False):
        return []
    if args.stop_after_steps is None:
        return [SaveProcessorCallback(processor)]
    return [StopAfterStepsCallback(args.stop_after_steps, processor)]


def train_or_resume(trainer, args):
    checkpoint = get_last_checkpoint(args.output_dir)
    stop = None if getattr(args, 'smoke_test', False) else args.stop_after_steps
    if checkpoint and stop is not None:
        state = json.loads((Path(checkpoint) / 'trainer_state.json').read_text())
        if args.max_steps and args.max_steps > 0 and state['max_steps'] != args.max_steps:
            raise ValueError(f'{checkpoint} uses a different scheduler horizon')
        if state['global_step'] >= stop:
            raise ValueError(f'{checkpoint} already reached stop_after_steps={stop}; refusing extra updates')
    trainer.train(resume_from_checkpoint=checkpoint)
    if stop is not None and trainer.state.global_step != stop:
        raise RuntimeError(f'Expected step {stop}, reached {trainer.state.global_step}')


def add_training_options(parser):
    parser.add_argument('--lr_scheduler_type', '--lr-scheduler-type', default='linear')
    parser.add_argument('--stop_after_steps', '--stop-after-steps', type=int)
    parser.add_argument('--skip_empty_targets', action='store_true')
    parser.add_argument('--save_raw_processor', action=argparse.BooleanOptionalAction, default=True)


def resolve_training_paths(args, root):
    for field in ('model_name_or_path', 'train_file', 'val_file', 'image_root', 'output_dir', 'resume_from_lora'):
        value = getattr(args, field, None)
        if value:
            setattr(args, field, str((root / value).resolve()))
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)


def load_model(factory, args):
    from transformers import PreTrainedModel
    dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else 'auto'
    key = 'dtype' if 'dtype' in inspect.signature(PreTrainedModel.from_pretrained).parameters else 'torch_dtype'
    model = factory.from_pretrained(args.model_name_or_path, **{key: dtype},
                                    attn_implementation=args.attn_implementation, trust_remote_code=True)
    model.config.use_cache = False
    return model


def response_labels(input_ids, tokenizer, attention_mask=None):
    """Supervise only the last assistant body, including its terminator if present."""
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if not header or not end:
        raise ValueError('Tokenizer lacks Qwen chat delimiters')
    ids = input_ids.tolist()
    start = next((i + len(header) for i in range(len(ids) - len(header), -1, -1)
                  if ids[i:i + len(header)] == header), None)
    if start is None:
        raise ValueError('Missing assistant header: check template and model_max_length')
    stop = next((i + len(end) for i in range(start, len(ids)) if ids[i:i + len(end)] == end), len(ids))
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    labels[start:stop] = input_ids[start:stop]
    if attention_mask is not None:
        labels.masked_fill_(attention_mask == 0, IGNORE_INDEX)
    if not labels.ne(IGNORE_INDEX).any():
        raise ValueError('Assistant fully truncated: increase model_max_length or reduce image budget')
    return labels


class QwenVLCompletionDataset(Dataset):
    """针对当前 JSONL 数据集格式的自定义 Dataset。

    仅支持标准的 messages + target 格式：
    {
      "messages": [
        {"role": "user", "content": [{"type": "image", "image": "images/327-xyz.png"}, {"type": "text", "text": "..."}]}
      ],
      "target": {"steps": "1) ... 2) ..."}
    }

    标签构造：仅 assistant 回复对应 token 计入 loss（实现语言建模式监督）。
    """
    def __init__(
        self,
        file_path: str,
        processor: Any,
        tokenizer: Any,
        image_root: str,
        max_samples: Optional[int] = None,
        model_max_length: int = 512,
        image_tokens_min: int = 256,
        image_tokens_max: int = 1024,
        video_tokens_min: int = 256,
        video_tokens_max: int = 4096,
        video_fps: Optional[float] = 2.0,
        video_num_frames: Optional[int] = None,
        skip_empty_targets: bool = False,
    ):
        self.file_path = file_path
        self.processor = processor
        self.tokenizer = tokenizer
        self.image_root = image_root
        self.model_max_length = model_max_length
        self.samples: List[Dict[str, Any]] = []
        # Retained for compatibility with video-capable launchers.
        self.video_fps = video_fps
        self.video_num_frames = video_num_frames

        # One merged vision token covers (patch_size * merge_size)^2 pixels.
        for kind, minimum, maximum in [('image', image_tokens_min, image_tokens_max),
                                       ('video', video_tokens_min, video_tokens_max)]:
            vision = getattr(processor, f'{kind}_processor', None)
            if vision is not None:
                area = (getattr(vision, 'patch_size', 16) * getattr(vision, 'merge_size', 2)) ** 2
                vision.size = {'longest_edge': int(maximum) * area, 'shortest_edge': int(minimum) * area}

        self.empty_targets = 0
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if 'steps' not in obj.get('target', {}):
                    raise ValueError(f'{file_path}: missing target.steps')
                if not str(obj['target']['steps']).strip():
                    self.empty_targets += 1
                    if skip_empty_targets:
                        continue
                self.samples.append(obj)
                if max_samples is not None and len(self.samples) >= max_samples:
                    break

        print(f'{file_path}: kept={len(self.samples)}, empty_targets={self.empty_targets}, '
              f'skip_empty_targets={skip_empty_targets}', flush=True)
        if not self.samples:
            raise ValueError(f'{file_path}: no samples retained')

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _make_abs_image_path(image_root: str, rel_path: str) -> str:
        """将相对路径转换为绝对路径

        特殊处理：如果 rel_path 中包含 'demo-data/images/'，
        会自动从image_root中提取子路径
        """
        # 从 'demo-data/images/xxx' 提取 'xxx' 部分
        if 'demo-data/images/' in rel_path:
            rel_path = rel_path.split('demo-data/images/', 1)[1]

        # 如果是绝对路径，直接返回
        if os.path.isabs(rel_path):
            return rel_path

        # 其他情况与 image_root 拼接
        abs_path = os.path.abspath(os.path.join(image_root, rel_path))
        return abs_path

    def _build_messages(self, raw):
        user = raw['messages'][0]
        if user['role'] != 'user':
            raise ValueError('Expected a user message')
        content = []
        for part in user['content']:
            kind = part['type']
            if kind in ('image', 'video'):
                content.append({'type': kind, kind: self._make_abs_image_path(self.image_root, part[kind])})
            elif kind == 'text':
                content.append({'type': kind, 'text': part['text']})
            else:
                raise ValueError(f'Unsupported content type: {kind}')
        answer = {'type': 'text', 'text': str(raw['target']['steps'])}
        return [{'role': 'user', 'content': content}, {'role': 'assistant', 'content': [answer]}]

    def __getitem__(self, idx):
        messages = self._build_messages(self.samples[idx])
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors='pt',
            truncation=True, max_length=self.model_max_length, add_generation_prompt=False,
        )
        ids = torch.as_tensor(inputs['input_ids']).reshape(-1)
        mask = inputs.get('attention_mask')
        mask = torch.ones_like(ids) if mask is None else torch.as_tensor(mask).reshape(-1)
        try:
            labels = response_labels(ids, self.tokenizer, mask)
        except ValueError as exc:
            raise ValueError(f'{self.file_path} sample {idx}: {exc}') from exc
        item = dict(input_ids=ids, labels=labels, attention_mask=mask)
        item.update({key: inputs[key] for key in VISION_KEYS if inputs.get(key) is not None})
        return item


class DataCollatorForQwenVL:
    def __init__(self, tokenizer, pad_to_multiple_of=None):
        self.pad_id = tokenizer.pad_token_id or 0
        self.multiple = pad_to_multiple_of or 1

    def __call__(self, batch):
        length = max(len(row['input_ids']) for row in batch)
        extra = -length % self.multiple
        output = {}
        for key, pad in [('input_ids', self.pad_id), ('attention_mask', 0), ('labels', IGNORE_INDEX)]:
            values = [row[key] if key != 'attention_mask' or key in row
                      else torch.ones_like(row['input_ids']) for row in batch]
            padded = torch.nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=pad)
            output[key] = torch.nn.functional.pad(padded, (0, extra), value=pad)
        output['labels'].masked_fill_(output['attention_mask'] == 0, IGNORE_INDEX)
        for key in VISION_KEYS:
            values = [row[key] for row in batch if key in row]
            if values:
                try:
                    output[key] = torch.cat(values, dim=0)
                except (RuntimeError, TypeError) as exc:
                    shapes = [getattr(v, 'shape', type(v).__name__) for v in values]
                    raise RuntimeError(f'Cannot concatenate {key}: {shapes}') from exc
        return output


def build_data(args, processor):
    # Snapshot before either tokenizer or vision budgets are changed.
    export_processor = deepcopy(processor) if args.save_raw_processor else processor
    tokenizer = processor.tokenizer
    tokenizer.model_max_length = args.model_max_length
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def dataset(path, limit):
        return QwenVLCompletionDataset(
            path, processor, tokenizer, args.image_root, max_samples=limit,
            model_max_length=args.model_max_length, skip_empty_targets=args.skip_empty_targets,
            image_tokens_min=args.image_tokens_min, image_tokens_max=args.image_tokens_max,
            video_tokens_min=args.video_tokens_min, video_tokens_max=args.video_tokens_max,
            video_fps=args.video_fps, video_num_frames=args.video_num_frames,
        )

    train = dataset(args.train_file, args.max_train_samples)
    val = dataset(args.val_file, args.max_eval_samples) if args.val_file else None
    return train, val, DataCollatorForQwenVL(tokenizer), export_processor


def build_training_args_kwargs(args, evaluation_strategy):
    training_args_kwargs = dict(
        output_dir=args.output_dir,
        lr_scheduler_type=args.lr_scheduler_type,
        seed=args.seed,
        data_seed=args.seed,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps if args.max_steps is not None else -1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        fp16=args.fp16,
        deepspeed=getattr(args, 'deepspeed', None),
        eval_strategy=evaluation_strategy,
        eval_steps=args.eval_steps,
        report_to=[],  # 关闭默认W&B等
        gradient_checkpointing=args.gradient_checkpointing,
        dataloader_pin_memory=True,
        dataloader_num_workers=args.num_workers,
        logging_strategy="steps",  # 确保只在指定步骤记录日志
        disable_tqdm=True,  # 禁用默认进度条，避免与自定义日志冲突
    )
    if args.gradient_checkpointing:
        training_args_kwargs['gradient_checkpointing_kwargs'] = {'use_reentrant': False}
    if args.num_workers > 0 and args.prefetch_factor is not None:
        training_args_kwargs["dataloader_prefetch_factor"] = args.prefetch_factor
    if getattr(args, "smoke_test", False):
        training_args_kwargs.update(save_strategy="no", logging_nan_inf_filter=False)
    return training_args_kwargs
