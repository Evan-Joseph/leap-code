# LEAP: Structured Supervision Targets for Compact VLM Task Planning

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="https://huggingface.co/EvanSirius/leap-ckpts"><img src="https://img.shields.io/badge/HuggingFace-Checkpoints-blue" alt="Checkpoints"></a>
  <a href="https://huggingface.co/datasets/EvanSirius/leap-agibot-processed"><img src="https://img.shields.io/badge/Dataset-Processed%20Splits-green" alt="Processed Dataset"></a>
  <a href="https://huggingface.co/datasets/EvanSirius/LOVE-Agibot-Beta"><img src="https://img.shields.io/badge/Dataset-LOVE--Agibot--Beta-teal" alt="Source Keyframes"></a>
  <a href="https://github.com/OpenMOSS/VLABench"><img src="https://img.shields.io/badge/Benchmark-VLABench-orange" alt="VLABench"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-gray" alt="MIT License"></a>
</p>

Official PyTorch training, LoRA rank-ablation, VLABench evaluation, and parser-contract audit code for **Structured Supervision Targets as a Procedural Interface for Reliable Parser-Gated Plan Generation in Compact Vision-Language Models**.

We fine-tune `Qwen3-VL-2B-Instruct` on `151,230` single-frame manipulation samples (`184` tasks from AgiBot-Beta) and evaluate zero-shot transfer across `4,500` episodes (`45` unseen tasks, `6` reasoning dimensions) on `VLABench`.

<p align="center">
  <img src="assets/leap_framework.png" width="96%" alt="LEAP supervision setup and two-stage symbolic contract audit" />
</p>

## Key Findings

- **Supervision target structure drives transfer**: Keeping the initial head-camera frame (`head_color`), prompt, response-only loss mask, and 5,000-step schedule fixed, ordered step targets raise the VLABench six-dimension macro average from `25.10` (Base) to `28.38` under Full SFT (`+3.29`, 10,000-resample paired bootstrap 95% CI `[2.88, 3.68]`, `p < 0.0001`) and `28.22` under rank-16 LoRA (`+3.13`, 95% CI `[2.50, 3.76]`, `p < 0.0001`). A same-domain task-restatement control trained on the exact same image-instruction pairs scores `24.26` macro on a stratified `n=225` VLABench subset (`-0.84` vs. Base; micro `25.15` vs. Base `25.98`).
- **Stage 1 syntax gate audit**: Relaxing Markdown fence and bracket extraction recovers `0 / 4,500` failed outputs across all models. Full SFT (5k) reaches `96.00%` strict JSON parse survival and cuts prose refusals by `91.2%` (`102 -> 9`), compared with `93.16%` for Base and `86.11%` for LoRA (5k), which fails mostly from `625` 512-token repetition loops.
- **Stage 2 entity type-normalization audit**: VLABench prompts ask for quoted string IDs (e.g., `"2"`) while ground truth stores unquoted integers (`2`), so strict equality penalizes prompt-faithful outputs. Normalizing entity ID types raises Full SFT (5k) from `28.38` to `38.90` (`+10.52`, `70.68%` skill-sequence match), ahead of Base (`35.66`) and LoRA 5k (`33.58`) in all six dimensions.

## Requirements

- **OS and Python**: Linux, Python 3.10, PyTorch 2.6.0 (CUDA 12.1), `transformers==4.57.0`, `peft==0.13.0` (exact versions in [`qwen-ft-env.yml`](qwen-ft-env.yml)).
- **GPU memory (tested on NVIDIA GPUs, BF16 + SDPA)**:
  - Inference and VLABench evaluation (`Qwen3-VL-2B`): ~8 GB VRAM.
  - LoRA ablation (`r=8..64`): ~16-24 GB VRAM.
  - Full-parameter SFT (`per_device_batch_size=6`, grad accum `6`, effective batch `36`): ~40-48 GB VRAM on a single GPU (reduce per-device batch size and increase accumulation steps for smaller GPUs).

## Quick Inference

Load the canonical `checkpoint-5000` Full SFT weights directly from HuggingFace:

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "EvanSirius/leap-ckpts"
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    subfolder="checkpoint-5000",
    torch_dtype=torch.bfloat16,
    device_map="auto",
).eval()

image = Image.open("scene_initial_frame.png").convert("RGB")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Task: Clean the microwave and range hood. List the ordered manipulation steps."},
        ],
    }
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
with torch.no_grad():
    out_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(processor.batch_decode(out_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0])
```

## Installation and Directory Layout

### 1. Clone and create environment

```bash
git clone --recursive https://github.com/Evan-Joseph/leap-code.git
cd leap-code

# If cloned without --recursive:
git submodule update --init --recursive

conda env create -f qwen-ft-env.yml
conda activate qwen-ft-env
```

### 2. Download base model, training splits, and VLABench data

```bash
# Base model: Qwen3-VL-2B-Instruct -> models/Qwen3-VL-2B-Instruct/
bash scripts/download/download_model.sh

# Processed supervision splits (151,230 train / 16,812 test) -> data/
hf download EvanSirius/leap-agibot-processed --repo-type dataset --local-dir data/
cat data/images.tar.gz.part* | tar -xzvf - -C data/

# VLABench evaluation set -> dataset/vlm_evaluation_v1.0/
python scripts/download/download_vlabench_with_retry.py
python scripts/utils/verify_dataset.py
```

### 3. Expected workspace layout

Scripts read default paths from [`configs/config.py`](configs/config.py):

```text
leap-code/
├── assets/                   # Figures referenced by README
├── configs/config.py         # Shared path and evaluation constants
├── data/                     # train_151230.jsonl, test_16812.jsonl, extracted images
├── dataset/vlm_evaluation_v1.0/  # VLABench 6-dimension evaluation scenes
├── models/Qwen3-VL-2B-Instruct/  # Base checkpoint
├── output/                   # Full SFT checkpoints (checkpoint-200 .. checkpoint-7000)
├── results/                  # VLABench evaluation logs and audit JSONs
├── scripts/
│   ├── download/             # Model and VLABench download helpers
│   ├── training/             # Full SFT training scripts
│   ├── ablation/             # LoRA rank-ablation scripts and README
│   ├── evaluation/           # VLABench evaluation, LLM-judge, and plotting scripts
│   ├── audit/                # Stage 1 syntax and Stage 2 type-normalization audits
│   ├── shell/                # Multi-model evaluation launchers
│   └── utils/                # Data preparation and integrity checks
├── VLABench/                 # Official VLABench submodule
├── eval.sh                   # Launcher wrapper for scripts/shell/
└── qwen-ft-env.yml           # Conda environment specification
```

## Training, Evaluation, and Contract Audit

### Full-parameter SFT

```bash
bash scripts/training/run-training.sh
# Or stop directly at the canonical 5,000-step budget:
bash scripts/training/run-training.sh --max-steps 5000
```

Defaults: `data/train_151230.jsonl`, `models/Qwen3-VL-2B-Instruct`, `2` epochs, BF16, SDPA attention, cosine schedule (peak LR `1.5e-5`, `800` warmup steps), effective batch size `36` (`6x6` gradient accumulation), saving checkpoints every 200 steps to `output/`.

### LoRA rank ablation

```bash
# Default preset: standard (r=16, alpha=32)
bash scripts/ablation/run-lora-training.sh

# Presets: light (r=8), standard (r=16), full (r=32), aggressive (r=64)
bash scripts/ablation/run-lora-training.sh --preset full

# Run the preset sweep (light, standard, full)
bash scripts/ablation/run-ablation-experiments.sh
```

See [`scripts/ablation/README.md`](scripts/ablation/README.md) for preset details, direct Python training calls, and LoRA evaluation flags.

### VLABench evaluation and two-stage contract audit

```bash
# Optional: download the released checkpoint-5000 directly for eval-only reproduction
hf download EvanSirius/leap-ckpts --include "checkpoint-5000/*" --local-dir output/

# 1. Greedy zero-shot evaluation across all six VLABench dimensions
python scripts/evaluation/run_vlm_evaluation.py \
    --checkpoint output/checkpoint-5000 \
    --dimension all

# 2. Stage 1 syntax gate audit (strict vs. relaxed code-fence parser; reads saved results/)
python scripts/audit/audit_parser_sensitivity.py

# 3. Stage 2 entity type-normalization audit (raw vs. canonical string IDs; reads saved results/)
python scripts/audit/audit_stage2_entity_contract.py
```

## VLABench Results

### Official strict parser (10,000 paired bootstrap 95% CIs)

| Setup | M&T | Semantic | Spatial | PhysicalLaw | Complex | CommonSense | Macro Avg | 95% Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-VL-2B` (Base) | 29.60 | 25.89 | 31.10 | 24.00 | 14.28 | 25.70 | 25.10 | `[24.71, 25.48]` |
| Task-Restatement Control (`n=225`) | 28.89 | 24.89 | 30.00 | 26.67 | 11.13 | 24.00 | 24.26 | — (micro: 25.15) |
| Ordered Steps + LoRA (`r=16`, 5k) | **33.18** | 26.73 | 30.70 | 29.60 | 19.02 | **30.10** | 28.22 | `[27.67, 28.77]` |
| **Ordered Steps + Full SFT (5k)** | 32.96 | **28.49** | **31.62** | **30.27** | **19.67** | 27.27 | **28.38** | **`[28.01, 28.75]`** |

### Two-stage symbolic contract audit (`N = 4,500`)

| Model | Parse Survival | Official Macro | Type-Norm Macro | Gain | M&T | Sem. | Spa. | Phy. | Cpx. | CS | Skill Match | Entity Match | Joint Step | Exact Plan |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-VL-2B` (Base) | 93.16% | 25.10 | 35.66 | **+10.56** | 45.33 | 40.13 | 39.92 | 24.00 | 24.62 | 39.92 | 62.52% | **26.62%** | 18.13% | 4.33% |
| Ordered Steps + LoRA (5k) | 86.11% | 28.22 | 33.58 | +5.36 | 42.18 | 32.60 | 36.85 | 29.60 | 23.47 | 36.65 | 60.12% | 23.78% | 18.31% | 2.41% |
| Ordered Steps + LoRA (7k) | 88.80% | **29.16** | 34.80 | +5.64 | 42.16 | 33.89 | 36.77 | **31.40** | 26.27 | 38.30 | 62.24% | 24.75% | 18.91% | 2.49% |
| Ordered Steps + Full SFT (7k) | **96.42%** | 28.37 | 38.84 | +10.47 | 46.91 | 40.84 | 40.90 | 30.80 | **32.89** | 40.67 | 70.58% | 26.49% | **22.35%** | **6.71%** |
| **Ordered Steps + Full SFT (5k)** | 96.00% | 28.38 | **38.90** | +10.52 | **47.09** | **41.51** | **40.95** | 30.33 | 32.49 | **41.02** | **70.68%** | 26.54% | 22.05% | 6.60% |

<p align="center">
  <img src="assets/visual_execution.png" width="94%" alt="Qualitative VLABench trajectory comparison across Base, LoRA 5k, and Full SFT 5k" />
</p>

## Released Artifacts

| Artifact | Link | Contents |
| :--- | :--- | :--- |
| Full SFT Checkpoints | [EvanSirius/leap-ckpts](https://huggingface.co/EvanSirius/leap-ckpts) | 35 Qwen3-VL-2B checkpoints (`checkpoint-200` to `checkpoint-7000`) |
| Processed Supervision Splits | [EvanSirius/leap-agibot-processed](https://huggingface.co/datasets/EvanSirius/leap-agibot-processed) | `train_151230.jsonl`, `test_16812.jsonl`, `all_168042.jsonl`, and initial-frame archives |
| Raw Keyframe Corpus | [EvanSirius/LOVE-Agibot-Beta](https://huggingface.co/datasets/EvanSirius/LOVE-Agibot-Beta) | 434 task-sharded AgiBot-Beta keyframe archives |
| Evaluation Benchmark | [OpenMOSS/VLABench](https://github.com/OpenMOSS/VLABench) | Six-dimension manipulation planning benchmark (git submodule) |
| Base Backbone | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | Pretrained 2B vision-language backbone |

## Citation

```bibtex
@article{gao2026structured,
  title={Structured Supervision Targets as a Procedural Interface for Reliable Parser-Gated Plan Generation in Compact Vision-Language Models},
  author={Shenzhou Gao and Peijian Zhang},
  year={2026}
}
```

If you use VLABench or Qwen3-VL in downstream experiments, please also cite [VLABench (arXiv:2412.18194)](https://arxiv.org/abs/2412.18194) and [Qwen3-VL (arXiv:2511.21631)](https://arxiv.org/abs/2511.21631).

## License

Code in this repository is released under the [MIT License](LICENSE). Model weights and datasets follow the licenses listed on their HuggingFace cards.
