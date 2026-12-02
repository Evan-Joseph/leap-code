# LoRA Rank-Ablation Scripts

Scripts in this directory train and evaluate LoRA adapters on `Qwen3-VL-2B-Instruct` for rank ablations (`r = 8, 16, 32, 64`).

## Files

| File | Role |
| :--- | :--- |
| `run-lora-finetuning.py` | LoRA training entrypoint supporting preset and custom ranks |
| `run-lora-training.sh` | Single-run shell wrapper (defaults to `standard`, 5,000 steps) |
| `run-ablation-experiments.sh` | Runs the `light`, `standard`, and `full` presets sequentially |
| `run_vlm_evaluation_lora.py` | Greedy (`do_sample=False`) VLABench evaluator for LoRA checkpoints |

## Presets

| Preset | `r` | `alpha` | Dropout | Target Modules |
| :--- | :---: | :---: | :---: | :--- |
| `light` | 8 | 16 | 0.10 | `q_proj, v_proj` |
| `standard` | 16 | 32 | 0.05 | `q_proj, k_proj, v_proj, o_proj` |
| `full` | 32 | 64 | 0.05 | Attention projections + MLP |
| `aggressive` | 64 | 128 | 0.05 | Attention projections + MLP |

All ablation runs default to `5,000` optimization steps to match the canonical Full SFT checkpoint budget.

## Usage

### Single run

```bash
# Default preset (standard: r=16, alpha=32, 5,000 steps)
bash scripts/ablation/run-lora-training.sh

# Select a preset
bash scripts/ablation/run-lora-training.sh --preset light

# Override step count or learning rate
bash scripts/ablation/run-lora-training.sh --preset full --lr 1e-4 --max-steps 5000
```

### Preset sweep

```bash
bash scripts/ablation/run-ablation-experiments.sh

# Custom step budget
MAX_STEPS=3000 bash scripts/ablation/run-ablation-experiments.sh
```

### Direct Python call

Explicit `--lora_r` and `--lora_alpha` flags override the selected `--lora_preset`. Set `--image_root ./` when JSONL image paths already include the `data/` prefix:

```bash
python scripts/ablation/run-lora-finetuning.py \
    --model_name_or_path ./models/Qwen3-VL-2B-Instruct \
    --train_file ./data/train_151230.jsonl \
    --image_root ./ \
    --output_dir ./output_lora_custom \
    --lora_preset standard \
    --lora_r 32 \
    --lora_alpha 64 \
    --bf16
```

### Evaluate a LoRA checkpoint

```bash
python scripts/ablation/run_vlm_evaluation_lora.py \
    --dimension M&T \
    --base_model_path ./models/Qwen3-VL-2B-Instruct \
    --lora_adapter_path ./output_lora_standard/checkpoint-5000 \
    --model_name lora_standard_5k \
    --output_dir ./results/lora_standard_5k
```
