#!/usr/bin/env bash
set -euo pipefail

# Resource-aware launcher for InternVL3-1B LoRA/QLoRA.
# Safe on single A10, and can optionally use multi-GPU torchrun when available.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

detect_cpu_cores() {
  if command -v nproc >/dev/null 2>&1; then
    nproc
    return
  fi
  if command -v getconf >/dev/null 2>&1; then
    getconf _NPROCESSORS_ONLN
    return
  fi
  if command -v sysctl >/dev/null 2>&1; then
    sysctl -n hw.logicalcpu
    return
  fi
  echo 4
}

detect_gpu_count() {
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    local raw="${CUDA_VISIBLE_DEVICES// /}"
    if [ -z "$raw" ]; then
      echo 0
      return
    fi
    IFS=',' read -r -a ids <<< "$raw"
    echo "${#ids[@]}"
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L | grep -c '^GPU '
    return
  fi
  echo 0
}

detect_first_gpu_mem_gb() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | awk '{print int($1/1024)}'
    return
  fi
  echo 0
}

detect_shm_mb() {
  if command -v df >/dev/null 2>&1; then
    local mb
    mb="$(df -Pm /dev/shm 2>/dev/null | awk 'NR==2{print $2}')"
    if [[ "$mb" =~ ^[0-9]+$ ]]; then
      echo "$mb"
      return
    fi
  fi
  echo 0
}

if [ -n "${PYTHON_PATH:-}" ] && [ -x "${PYTHON_PATH}" ]; then
  :
elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
  PYTHON_PATH="${CONDA_PREFIX}/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_PATH="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_PATH="$(command -v python)"
else
  echo "No python executable found. Set PYTHON_PATH or activate conda env."
  exit 1
fi

CPU_CORES="$(detect_cpu_cores)"
GPU_COUNT="$(detect_gpu_count)"
FIRST_GPU_MEM_GB="$(detect_first_gpu_mem_gb)"
SHM_MB="$(detect_shm_mb)"

MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/models/InternVL3-1B-hf}"
if [ -n "${TRAIN_FILE:-}" ]; then
  TRAIN_FILE="$TRAIN_FILE"
elif [ -f "$REPO_ROOT/data/internvl3/leap_agibot_train/train.jsonl" ]; then
  TRAIN_FILE="$REPO_ROOT/data/internvl3/leap_agibot_train/train.jsonl"
else
  TRAIN_FILE="$REPO_ROOT/data/train_151230.jsonl"
fi
IMAGE_ROOT="${IMAGE_ROOT:-$REPO_ROOT}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/output_internvl3_1b_lora_a10}"

TRAIN_PROFILE="${TRAIN_PROFILE:-auto}"   # auto|safe|a100_fast

MAX_STEPS="${MAX_STEPS:-7000}"
SAVE_STEPS="${SAVE_STEPS:-500}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACC="${GRAD_ACC:-}"
LR="${LR:-1e-4}"
WARMUP_STEPS="${WARMUP_STEPS:-200}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-4096}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-0}"
SEED="${SEED:-42}"
LOGGING_STEPS="${LOGGING_STEPS:-20}"

LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj}"

USE_4BIT="${USE_4BIT:-}"
USE_BF16="${USE_BF16:-1}"
USE_GRAD_CP="${USE_GRAD_CP:-1}"
USE_TORCH_COMPILE="${USE_TORCH_COMPILE:-0}"
TORCH_COMPILE_MODE="${TORCH_COMPILE_MODE:-max-autotune}"

USE_MULTI_GPU="${USE_MULTI_GPU:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-}"
DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR:-2}"
DATALOADER_PERSISTENT_WORKERS="${DATALOADER_PERSISTENT_WORKERS:-1}"
DISABLE_TQDM="${DISABLE_TQDM:-0}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-auto}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
DDP_FIND_UNUSED="${DDP_FIND_UNUSED:-auto}"
DDP_TIMEOUT_SECONDS="${DDP_TIMEOUT_SECONDS:-600}"
NCCL_P2P_DISABLE_VALUE="${NCCL_P2P_DISABLE_VALUE:-auto}"  # auto|0|1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --train-file) TRAIN_FILE="$2"; shift 2 ;;
    --image-root) IMAGE_ROOT="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --save-steps) SAVE_STEPS="$2"; shift 2 ;;
    --save-total-limit) SAVE_TOTAL_LIMIT="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --grad-acc) GRAD_ACC="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --warmup-steps) WARMUP_STEPS="$2"; shift 2 ;;
    --model-max-length) MODEL_MAX_LENGTH="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --logging-steps) LOGGING_STEPS="$2"; shift 2 ;;
    --num-workers) DATALOADER_WORKERS="$2"; shift 2 ;;
    --prefetch-factor) DATALOADER_PREFETCH_FACTOR="$2"; shift 2 ;;
    --resume-from) RESUME_FROM_CHECKPOINT="$2"; shift 2 ;;
    --train-profile) TRAIN_PROFILE="$2"; shift 2 ;;
    --attn-impl) ATTN_IMPL="$2"; shift 2 ;;
    --single-gpu) USE_MULTI_GPU=0; NPROC_PER_NODE=1; shift ;;
    --multi-gpu) USE_MULTI_GPU=1; shift ;;
    --nproc-per-node) NPROC_PER_NODE="$2"; shift 2 ;;
    --disable-tqdm) DISABLE_TQDM=1; shift ;;
    --ddp-find-unused) DDP_FIND_UNUSED="$2"; shift 2 ;;
    --ddp-timeout) DDP_TIMEOUT_SECONDS="$2"; shift 2 ;;
    --nccl-p2p-disable) NCCL_P2P_DISABLE_VALUE="$2"; shift 2 ;;
    --no-4bit) USE_4BIT=0; shift ;;
    --no-bf16) USE_BF16=0; shift ;;
    --no-grad-checkpointing) USE_GRAD_CP=0; shift ;;
    --torch-compile) USE_TORCH_COMPILE=1; shift ;;
    --no-persistent-workers) DATALOADER_PERSISTENT_WORKERS=0; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: run_train_internvl3_1b_lora_a10.sh [options]
  --model-path PATH
  --train-file PATH
  --image-root PATH
  --output-dir PATH
  --max-steps N
  --save-steps N
  --save-total-limit N   (<=0 means keep all checkpoints)
  --batch-size N
  --grad-acc N
  --lr FLOAT
  --warmup-steps N
  --model-max-length N
  --seed N
  --logging-steps N
  --num-workers N
  --prefetch-factor N
  --resume-from auto|none|CHECKPOINT_PATH
  --train-profile auto|safe|a100_fast
  --attn-impl sdpa|eager|flash_attention_2
  --single-gpu
  --multi-gpu
  --nproc-per-node N
  --disable-tqdm
  --ddp-find-unused auto|true|false
  --ddp-timeout N
  --nccl-p2p-disable auto|0|1
  --no-4bit
  --no-bf16
  --no-grad-checkpointing
  --torch-compile
  --no-persistent-workers
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

case "$TRAIN_PROFILE" in
  auto|safe|a100_fast) ;;
  *)
    echo "Invalid TRAIN_PROFILE: $TRAIN_PROFILE (expected auto|safe|a100_fast)"
    exit 1
    ;;
esac

if [ "$TRAIN_PROFILE" = "auto" ]; then
  if [ "$FIRST_GPU_MEM_GB" -ge 39 ]; then
    TRAIN_PROFILE="a100_fast"
  else
    TRAIN_PROFILE="safe"
  fi
fi

if [ -z "$GRAD_ACC" ]; then
  if [ "$TRAIN_PROFILE" = "a100_fast" ]; then
    GRAD_ACC=8
  else
    GRAD_ACC=16
  fi
fi

if [ -z "$USE_4BIT" ]; then
  if [ "$TRAIN_PROFILE" = "a100_fast" ]; then
    USE_4BIT=0
  else
    USE_4BIT=1
  fi
fi

if [ "$GPU_COUNT" -le 1 ]; then
  USE_MULTI_GPU=0
fi
if [ "$USE_MULTI_GPU" -eq 0 ]; then
  NPROC_PER_NODE=1
fi
if [ -z "$NPROC_PER_NODE" ]; then
  if [ "$USE_MULTI_GPU" -eq 1 ]; then
    NPROC_PER_NODE="$GPU_COUNT"
  else
    NPROC_PER_NODE=1
  fi
fi
if [ "$NPROC_PER_NODE" -lt 1 ]; then
  NPROC_PER_NODE=1
fi

if [ -z "$DATALOADER_WORKERS" ]; then
  if [ "$NPROC_PER_NODE" -gt 1 ]; then
    DATALOADER_WORKERS="$(( (CPU_CORES - 1) / NPROC_PER_NODE ))"
  else
    DATALOADER_WORKERS="$(( CPU_CORES - 2 ))"
  fi
  if [ "$DATALOADER_WORKERS" -lt 1 ]; then
    DATALOADER_WORKERS=1
  fi
  if [ "$DATALOADER_WORKERS" -gt 4 ]; then
    DATALOADER_WORKERS=4
  fi
fi

# Torch dataloader workers rely on shared memory. Keep the default conservative on small /dev/shm.
if [ "$SHM_MB" -gt 0 ] && [ "$DATALOADER_WORKERS" -gt 0 ]; then
  if [ "$SHM_MB" -lt 3072 ]; then
    DATALOADER_WORKERS=0
    DATALOADER_PERSISTENT_WORKERS=0
  elif [ "$SHM_MB" -lt 8192 ] && [ "$DATALOADER_WORKERS" -gt 2 ]; then
    DATALOADER_WORKERS=2
  fi
fi

case "$NCCL_P2P_DISABLE_VALUE" in
  auto|0|1) ;;
  *)
    echo "Invalid NCCL_P2P_DISABLE_VALUE: $NCCL_P2P_DISABLE_VALUE (expected auto|0|1)"
    exit 1
    ;;
esac

if [ "$USE_MULTI_GPU" -eq 1 ] && [ "$NPROC_PER_NODE" -gt 1 ]; then
  if [ "$NCCL_P2P_DISABLE_VALUE" = "auto" ]; then
    # Prefer stability over peak bandwidth for mixed cloud topologies.
    export NCCL_P2P_DISABLE=1
  else
    export NCCL_P2P_DISABLE="$NCCL_P2P_DISABLE_VALUE"
  fi
fi

THREADS_PER_PROC="$(( CPU_CORES / NPROC_PER_NODE ))"
if [ "$THREADS_PER_PROC" -lt 1 ]; then
  THREADS_PER_PROC=1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$THREADS_PER_PROC}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

echo "========================================="
echo "InternVL3-1B LoRA (A10 preset)"
echo "========================================="
echo "TRAIN_PROFILE=$TRAIN_PROFILE"
echo "CPU_CORES=$CPU_CORES GPU_COUNT=$GPU_COUNT FIRST_GPU_MEM_GB=$FIRST_GPU_MEM_GB SHM_MB=$SHM_MB"
echo "MODEL_PATH=$MODEL_PATH"
echo "TRAIN_FILE=$TRAIN_FILE"
echo "IMAGE_ROOT=$IMAGE_ROOT"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "MAX_STEPS=$MAX_STEPS SAVE_STEPS=$SAVE_STEPS"
echo "SAVE_TOTAL_LIMIT=$SAVE_TOTAL_LIMIT (<=0 means keep all)"
echo "BATCH_SIZE=$BATCH_SIZE GRAD_ACC=$GRAD_ACC"
echo "LR=$LR WARMUP_STEPS=$WARMUP_STEPS"
echo "MODEL_MAX_LENGTH=$MODEL_MAX_LENGTH"
echo "USE_4BIT=$USE_4BIT USE_BF16=$USE_BF16 USE_GRAD_CP=$USE_GRAD_CP USE_TORCH_COMPILE=$USE_TORCH_COMPILE"
echo "DATALOADER_WORKERS=$DATALOADER_WORKERS PREFETCH=$DATALOADER_PREFETCH_FACTOR PERSISTENT=$DATALOADER_PERSISTENT_WORKERS"
echo "NPROC_PER_NODE=$NPROC_PER_NODE USE_MULTI_GPU=$USE_MULTI_GPU DDP_FIND_UNUSED=$DDP_FIND_UNUSED"
echo "DDP_TIMEOUT_SECONDS=$DDP_TIMEOUT_SECONDS"
echo "NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-unset} (source=$NCCL_P2P_DISABLE_VALUE)"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$MKL_NUM_THREADS"
echo "========================================="

ARGS=(
  --model_name_or_path "$MODEL_PATH"
  --train_file "$TRAIN_FILE"
  --image_root "$IMAGE_ROOT"
  --output_dir "$OUTPUT_DIR"
  --max_steps "$MAX_STEPS"
  --save_steps "$SAVE_STEPS"
  --per_device_train_batch_size "$BATCH_SIZE"
  --gradient_accumulation_steps "$GRAD_ACC"
  --learning_rate "$LR"
  --warmup_steps "$WARMUP_STEPS"
  --model_max_length "$MODEL_MAX_LENGTH"
  --save_total_limit "$SAVE_TOTAL_LIMIT"
  --seed "$SEED"
  --logging_steps "$LOGGING_STEPS"
  --dataloader_num_workers "$DATALOADER_WORKERS"
  --resume_from_checkpoint "$RESUME_FROM_CHECKPOINT"
  --ddp_find_unused_parameters "$DDP_FIND_UNUSED"
  --ddp_timeout_seconds "$DDP_TIMEOUT_SECONDS"
  --lora_r "$LORA_R"
  --lora_alpha "$LORA_ALPHA"
  --lora_dropout "$LORA_DROPOUT"
  --lora_target_modules "$LORA_TARGET_MODULES"
  --attn_implementation "$ATTN_IMPL"
)

if [ "$USE_4BIT" -eq 1 ]; then
  ARGS+=(--use_4bit)
fi
if [ "$USE_BF16" -eq 1 ]; then
  ARGS+=(--bf16)
fi
if [ "$USE_GRAD_CP" -eq 1 ]; then
  ARGS+=(--gradient_checkpointing)
fi
if [ "$DISABLE_TQDM" -eq 1 ]; then
  ARGS+=(--disable_tqdm)
fi
if [ "$DATALOADER_WORKERS" -gt 0 ]; then
  ARGS+=(--dataloader_prefetch_factor "$DATALOADER_PREFETCH_FACTOR")
  if [ "$DATALOADER_PERSISTENT_WORKERS" -eq 1 ]; then
    ARGS+=(--dataloader_persistent_workers)
  fi
fi
if [ "$USE_TORCH_COMPILE" -eq 1 ]; then
  ARGS+=(--torch_compile --torch_compile_mode "$TORCH_COMPILE_MODE")
fi

if [ "$USE_MULTI_GPU" -eq 1 ] && [ "$NPROC_PER_NODE" -gt 1 ]; then
  exec "$PYTHON_PATH" -m torch.distributed.run --standalone --nproc_per_node "$NPROC_PER_NODE" \
    "$REPO_ROOT/scripts/internvl3/train_internvl3_1b_lora.py" "${ARGS[@]}"
fi

exec "$PYTHON_PATH" "$REPO_ROOT/scripts/internvl3/train_internvl3_1b_lora.py" "${ARGS[@]}"
