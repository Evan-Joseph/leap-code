# InternVL3-1B Supplementary Experiment Kit (A10 24G)

This directory adds an isolated pipeline for InternVL3-1B experiments.
It does **not** modify existing Qwen/LEAP scripts.

## Added files

- `prepare_internvl3_data.py`: Convert LEAP JSONL to InternVL chat-format JSONL + meta.
- `train_internvl3_1b_lora.py`: Single-GPU LoRA/QLoRA training script for `InternVL3-1B-hf`.
- `run_train_internvl3_1b_lora_a10.sh`: A10-friendly training launcher.
- `server_prepare_hf_assets.sh`: Server-side asset bootstrap (HF CLI + model/dataset download only).
- `merge_lora_adapter.py`: Merge LoRA adapter into base model for inference.
- `run_eval_internvl3_1b_all_dims.sh`: Run 6-dimension VLABench evaluation using existing evaluator.
- `run_merge_and_eval_internvl3_1b.sh`: Merge adapter checkpoint and evaluate all dimensions.

Environment file:
- `envs/internvl3_1b_a10.yml`

## 1) Create environment

```bash
cd /path/to/leap-code
conda env create -f envs/internvl3_1b_a10.yml
conda activate internvl3-1b-a10
```

## 2) Download prerequisites

### 2.1 Model

```bash
huggingface-cli download OpenGVLab/InternVL3-1B-hf --local-dir models/InternVL3-1B-hf
```

### 2.2 Training set

Download your training set from:
- `EvanSirius/leap-agibot-processed`

Expected local asset examples:
- `data/train_151230.jsonl`
- `data/images/*.png` (or other image extensions)

### 2.3 VLABench

Use your existing downloader and verify:

```bash
python scripts/download/download_vlabench_with_retry.py --dimensions "M&T" "CommonSense" "Semantic" "Spatial" "PhysicsLaw" "Complex"
python scripts/utils/verify_dataset.py
```

### 2.4 Fresh server asset bootstrap (no training env)

```bash
bash scripts/internvl3/server_prepare_hf_assets.sh \
  --asset-root /path/to/LEAP_assets
```

Optional:
- `HF_TOKEN=...` for private/gated repos
- `--hf-endpoint https://hf-mirror.com` to override endpoint if needed

## 3) Optional: Convert LEAP JSONL into InternVL format

This conversion is useful when you want explicit InternVL `meta.json` + annotation files.

```bash
python scripts/internvl3/prepare_internvl3_data.py \
  --input_jsonl data/train_151230.jsonl \
  --image_root . \
  --output_dir data/internvl3 \
  --dataset_name leap_agibot_train \
  --split train \
  --skip_missing_image
```

Generated files:
- `data/internvl3/leap_agibot_train/train.jsonl`
- `data/internvl3/leap_agibot_train/meta.json`
- `data/internvl3/leap_agibot_train/prepare_report.json`

## 4) Train (single A10 24G preset)

Default command:

```bash
bash scripts/internvl3/run_train_internvl3_1b_lora_a10.sh
```

The launcher now prefers `data/internvl3/leap_agibot_train/train.jsonl` (if present),
and falls back to `data/train_151230.jsonl`.
It is now resource-aware:
- auto-selects `safe` / `a100_fast` profile by detected GPU memory;
- auto-selects dataloader workers from CPU cores;
- supports multi-GPU `torchrun` when multiple visible GPUs are available.
- auto-tunes dataloader workers for small `/dev/shm` to avoid bus-error crashes.

Useful overrides:

```bash
bash scripts/internvl3/run_train_internvl3_1b_lora_a10.sh \
  --train-file data/train_151230.jsonl \
  --output-dir output_internvl3_1b_lora_a10 \
  --max-steps 5000 \
  --batch-size 1 \
  --grad-acc 16
```

Throughput-oriented examples:

```bash
# Force A100 throughput profile (full-precision LoRA by default, no 4bit)
bash scripts/internvl3/run_train_internvl3_1b_lora_a10.sh \
  --train-profile a100_fast

# Explicitly launch multi-GPU if two cards are visible
bash scripts/internvl3/run_train_internvl3_1b_lora_a10.sh \
  --multi-gpu \
  --nproc-per-node 2 \
  --nccl-p2p-disable 1 \
  --num-workers 2 \
  --prefetch-factor 2

# Keep concise console logs while preserving step metrics
bash scripts/internvl3/run_train_internvl3_1b_lora_a10.sh \
  --logging-steps 20 \
  --disable-tqdm
```

## 5) Evaluate baseline model

```bash
MODEL_PATH=models/InternVL3-1B-hf \
CONFIG_NAME=internvl3_1b_0shot \
bash scripts/internvl3/run_eval_internvl3_1b_all_dims.sh
```

## 6) Evaluate LoRA checkpoint

Merge + evaluate checkpoint:

```bash
LORA_PATH=output_internvl3_1b_lora_a10/checkpoint-5000 \
MERGED_MODEL_PATH=models/iv3_1b_merged_ckpt5000 \
CONFIG_NAME=internvl3_1b_lora_ckpt5000 \
bash scripts/internvl3/run_merge_and_eval_internvl3_1b.sh
```

Repeat for `checkpoint-7000` for training-aligned comparisons.

## Recommended experiment matrix (minimum)

1. `InternVL3-1B` baseline (`0-shot`, all 6 dimensions)
2. `InternVL3-1B + LoRA` `checkpoint-5000`
3. `InternVL3-1B + LoRA` `checkpoint-7000`

Then run your existing:
- `scripts/evaluation/summarize_experiment_matrix.py`
- `scripts/evaluation/analyze_error_taxonomy.py`
- `scripts/evaluation/analyze_robustness.py`

## Expected wall-clock on A10 24G (single GPU)

- Environment setup: ~1-3h
- Data readiness (depends on network): ~2-10h
- LoRA train to 5000/7000 steps: ~10-24h
- Eval per model variant (6 dims): ~6-12h

## Notes

- This pipeline defaults to QLoRA (`--use_4bit`) for A10 memory safety.
- On 40G A100, `a100_fast` profile defaults to non-4bit LoRA for better speed.
- The trainer disables processor-level truncation to avoid InternVL image-token mismatch; default `MODEL_MAX_LENGTH=4096`.
- If numerical instability appears, retry without 4-bit:
  `bash scripts/internvl3/run_train_internvl3_1b_lora_a10.sh --no-4bit`
- If DDP hangs or is unstable in your driver/runtime stack, force single-GPU:
  `bash scripts/internvl3/run_train_internvl3_1b_lora_a10.sh --single-gpu`
- Keep `save_steps` moderate (e.g., 500) to control storage usage.
