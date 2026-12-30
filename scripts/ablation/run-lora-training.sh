#!/usr/bin/env bash
# ================================================
# LoRA 消融实验启动脚本  run-lora-training.sh
# ================================================
# 核心策略说明：
# 1) 使用 PEFT 库的 LoRA 适配器进行参数高效微调。
# 2) 支持多种预设配置：standard, light, full, aggressive。
# 3) 相比全量微调，LoRA 训练速度更快、显存占用更低。
# 4) 适用于消融实验：对比不同 LoRA 配置的效果。
#
# 使用前请确保已激活 Conda 环境: conda activate qwen-ft-env
# ================================================
set -euo pipefail

if [[ -z "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# 获取脚本所在目录（绝对路径）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 获取工作区根目录（scripts/ablation 的上两级）
WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# ===================== 基础配置 =====================
MODEL_DIR="${WORK_DIR}/models/Qwen3-VL-2B-Instruct"
TRAIN_FILE="${WORK_DIR}/data/train_151230.jsonl"
IMAGE_ROOT="${WORK_DIR}/"

# ===================== LoRA 配置 =====================
# 预设选项: standard, light, full, aggressive
LORA_PRESET="${LORA_PRESET:-standard}"
LORA_R=""
LORA_ALPHA=""
LORA_DROPOUT=""
TARGET_MODULES=""

# 输出目录（根据预设自动命名）
OUTPUT_DIR="${WORK_DIR}/output_lora_${LORA_PRESET}"

# ===================== 训练超参数 =====================
MAX_STEPS=7000                                    # 最大训练步数（对齐全量微调 2 Epochs）
LR_SCHEDULER_TYPE=linear
STOP_AFTER_STEPS=""
EPOCHS=2                                          # 训练轮数（当 MAX_STEPS 设置时会被忽略）
BATCH_SIZE=4                                      # 降低单卡批大小以防 OOM
GRAD_ACC=9                                        # 增加梯度累积，保持等效全局批 = 36 (4 * 9)
LR=2e-4                                          # 初始学习率（LoRA 通常使用更高的学习率）
WARMUP_STEPS=800                                 # 预热步数（对齐全量微调）
WEIGHT_DECAY=0.01                                 # 权重衰减
LOGGING_STEPS=10                                  # 日志打印频率
SAVE_STEPS=1000                                   # checkpoint 保存频率（收紧防 Stage 3 高秩 LoRA 爆盘）
SAVE_TOTAL_LIMIT=2                                # 最多保留 2 个旋转 checkpoint（完训后再清理非终态与 optimizer.pt）
SEED=42                                           # 随机种子
NUM_WORKERS=4                                     # DataLoader 工作进程数
PREFETCH_FACTOR=2                                 # DataLoader 预取因子（仅 num_workers > 0 生效）
ATTN_IMPL="sdpa"                                 # 使用 PyTorch SDPA
BF16_FLAG="--bf16"                               # 混合精度训练
GRAD_CP_FLAG="--gradient_checkpointing"          # 开启梯度检查点以大幅节省显存

usage() {
    cat <<'EOF'
Usage: run-lora-training.sh [options]

Options:
  --model-dir PATH        Override base model directory
  --image-root PATH       Override image root
  --preset NAME           LoRA preset: standard|light|full|aggressive (default: standard)
  --train-file PATH       Override train JSONL file
  --lora-r N              Override LoRA rank
  --lora-alpha N          Override LoRA alpha
  --lora-dropout FLOAT    Override LoRA dropout
  --target-modules SPEC   Override target modules: attn|attn_mlp|comma-separated list
  --lr FLOAT              Learning rate (default: 2e-4)
  --lr-scheduler-type S   HF scheduler (default: linear)
  --stop-after-steps N    Save and stop without changing scheduler horizon
  --epochs N              Number of epochs
  --batch-size N          Per-device train batch size (default: 4)
  --grad-acc N            Gradient accumulation steps (default: 9)
  --output-dir PATH       Override output directory
  --max-steps N           Max training steps (default: 7000)
  --save-steps N          Checkpoint save frequency (default: 1000)
  --save-total-limit N    Max checkpoints kept during training (default: 2)
  --seed N                Random seed (default: 42)
  --num-workers N         DataLoader num_workers (default: 4)
  --prefetch-factor N     DataLoader prefetch_factor (default: 2)
  -h, --help              Show this help
EOF
}

# ===================== 参数解析 =====================
# 支持通过命令行参数覆盖配置
while [[ $# -gt 0 ]]; do
    case $1 in
        --model-dir)
            MODEL_DIR="$2"
            shift 2
            ;;
        --image-root)
            IMAGE_ROOT="$2"
            shift 2
            ;;
        --preset)
            LORA_PRESET="$2"
            OUTPUT_DIR="${WORK_DIR}/output_lora_${LORA_PRESET}"
            shift 2
            ;;
        --train-file)
            TRAIN_FILE="$2"
            shift 2
            ;;
        --lora-r)
            LORA_R="$2"
            shift 2
            ;;
        --lora-alpha)
            LORA_ALPHA="$2"
            shift 2
            ;;
        --lora-dropout)
            LORA_DROPOUT="$2"
            shift 2
            ;;
        --target-modules)
            TARGET_MODULES="$2"
            shift 2
            ;;
        --lr)
            LR="$2"
            shift 2
            ;;
        --lr-scheduler-type) LR_SCHEDULER_TYPE="$2"; shift 2 ;;
        --stop-after-steps) STOP_AFTER_STEPS="$2"; shift 2 ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --grad-acc)
            GRAD_ACC="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --max-steps)
            MAX_STEPS="$2"
            shift 2
            ;;
        --save-steps)
            SAVE_STEPS="$2"
            shift 2
            ;;
        --save-total-limit)
            SAVE_TOTAL_LIMIT="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --num-workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --prefetch-factor)
            PREFETCH_FACTOR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            usage
            exit 1
            ;;
    esac
done

# ===================== 路径转换 =====================
MODEL_DIR="$(cd "${MODEL_DIR}" 2>/dev/null && pwd || echo "${MODEL_DIR}")"
TRAIN_FILE="$(cd "$(dirname "${TRAIN_FILE}")" 2>/dev/null && echo "$(pwd)/$(basename "${TRAIN_FILE}")" || echo "${TRAIN_FILE}")"
IMAGE_ROOT="$(cd "${IMAGE_ROOT}" 2>/dev/null && pwd || echo "${IMAGE_ROOT}")"
OUTPUT_DIR="$(mkdir -p "${OUTPUT_DIR}" && cd "${OUTPUT_DIR}" && pwd)"

# ===================== 环境检查 =====================
if [ ! -d "${MODEL_DIR}" ]; then
    echo "错误: 模型目录 ${MODEL_DIR} 不存在!"
    echo "请先运行 scripts/download/download_model.sh 脚本下载预训练模型"
    exit 1
fi

# ===================== 打印配置 =====================
echo "================================================"
echo "LoRA 消融实验训练配置"
echo "================================================"
echo "LoRA 预设: ${LORA_PRESET}"
echo "模型目录: ${MODEL_DIR}"
echo "训练文件: ${TRAIN_FILE}"
echo "输出目录: ${OUTPUT_DIR}"
echo "学习率: ${LR}"
echo "批次大小: ${BATCH_SIZE}"
echo "梯度累积: ${GRAD_ACC}"
echo "最大步数: ${MAX_STEPS}"
echo "LoRA 覆盖: r=${LORA_R:-<preset>}, alpha=${LORA_ALPHA:-<preset>}, dropout=${LORA_DROPOUT:-<preset>}, target_modules=${TARGET_MODULES:-<preset>}"
echo "SEED: ${SEED}"
echo "DataLoader: num_workers=${NUM_WORKERS}, prefetch_factor=${PREFETCH_FACTOR}, seed=${SEED}"
echo "================================================"

mkdir -p "${OUTPUT_DIR}"

EXTRA_LORA_ARGS=()
if [ -n "${LORA_R}" ]; then EXTRA_LORA_ARGS+=(--lora-r "${LORA_R}"); fi
if [ -n "${LORA_ALPHA}" ]; then EXTRA_LORA_ARGS+=(--lora-alpha "${LORA_ALPHA}"); fi
if [ -n "${LORA_DROPOUT}" ]; then EXTRA_LORA_ARGS+=(--lora-dropout "${LORA_DROPOUT}"); fi
if [ -n "${TARGET_MODULES}" ]; then EXTRA_LORA_ARGS+=(--target-modules "${TARGET_MODULES}"); fi

# ===================== 启动训练 =====================
SCHEDULE_ARGS=(--lr_scheduler_type "${LR_SCHEDULER_TYPE}")
if [[ -n "${STOP_AFTER_STEPS}" ]]; then
  SCHEDULE_ARGS+=(--stop_after_steps "${STOP_AFTER_STEPS}")
fi
"${PYTHON_BIN}" "${SCRIPT_DIR}/run-lora-finetuning.py" \
  --model_name_or_path "${MODEL_DIR}" \
  --train_file "${TRAIN_FILE}" \
  --image_root "${IMAGE_ROOT}" \
  --output_dir "${OUTPUT_DIR}" \
  --lora_preset "${LORA_PRESET}" \
  ${EXTRA_LORA_ARGS[@]+"${EXTRA_LORA_ARGS[@]}"} \
  --max_steps "${MAX_STEPS}" \
  --per_device_train_batch_size "${BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACC}" \
  "${SCHEDULE_ARGS[@]}" \
  --learning_rate "${LR}" \
  --warmup_steps "${WARMUP_STEPS}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --logging_steps "${LOGGING_STEPS}" \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT}" \
  --model_max_length 4096 \
  --num_workers "${NUM_WORKERS}" \
  --prefetch_factor "${PREFETCH_FACTOR}" \
  --seed "${SEED}" \
  --attn_implementation "${ATTN_IMPL}" \
  --image_tokens_max 768 \
  ${BF16_FLAG} \
  ${GRAD_CP_FLAG}

# 完训即收紧磁盘：仅保留目标 checkpoint-${STOP_AFTER_STEPS} 的推理权重，删除中间 ckpt 与 optimizer.pt
if [[ -n "${STOP_AFTER_STEPS}" && -f "${OUTPUT_DIR}/checkpoint-${STOP_AFTER_STEPS}/adapter_config.json" ]]; then
  for ckpt_dir in "${OUTPUT_DIR}"/checkpoint-*; do
    if [[ -d "${ckpt_dir}" && "$(basename "${ckpt_dir}")" != "checkpoint-${STOP_AFTER_STEPS}" ]]; then
      rm -rf "${ckpt_dir}"
    fi
  done
  rm -f "${OUTPUT_DIR}/checkpoint-${STOP_AFTER_STEPS}/optimizer.pt" \
        "${OUTPUT_DIR}/checkpoint-${STOP_AFTER_STEPS}/scheduler.pt" \
        "${OUTPUT_DIR}/checkpoint-${STOP_AFTER_STEPS}/rng_state.pth"
fi
