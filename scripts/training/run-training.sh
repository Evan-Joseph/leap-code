#!/usr/bin/env bash
# ================================================
# 正式全量训练启动脚本  run-training.sh
# ================================================
# 核心策略说明：
# 1) 不编译 flash-attn：避免在付费机器上耗费额外编译时间与潜在的CUDA编译不稳定。
# 2) 使用 PyTorch 原生 Scaled Dot Product Attention (SDPA) (--attn_implementation=sdpa)：
#    - SDPA 在 PyTorch 2.x 中已高度优化，支持多种后端（FlashAttention / Math / MemEfficient）自动选择。
#    - 免编译，直接利用现有 GPU 能力；在多模态场景中稳定性更佳。
# 3) 全量训练：不启用 LoRA；保持 run-finetuning.py 默认全参可训练。
# 4) 训练时长较长：请结合 logging_steps 与 save_steps 监控进度与中途断点。
#
# 使用前请确保已激活 Conda 环境: conda activate qwen-ft-env
# 并已通过 pip 安装对齐的依赖版本（transformers Git 提交、torch 等）。
#
# 注意：在运行此脚本之前，请先运行 ./download_model.sh 脚本下载预训练模型
# ================================================
set -euo pipefail

if [[ -z "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# 获取脚本所在目录（绝对路径）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 获取工作区根目录（scripts/training 的上两级；兼容旧目录布局）
if [ -d "${SCRIPT_DIR}/../../data" ] || [ -d "${SCRIPT_DIR}/../../models" ]; then
  WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  WORK_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

MODEL_DIR="${WORK_DIR}/models/Qwen3-VL-2B-Instruct"          # 预训练模型本地目录
TRAIN_FILE="${WORK_DIR}/data/train_151230.jsonl"             # 训练集 (151k数据) 
IMAGE_ROOT="${WORK_DIR}/"                         # 图像根路径 
OUTPUT_DIR="${WORK_DIR}/output" # 正式输出目录

# 转换为绝对路径（确保从任何目录执行都能正确找到文件）
MODEL_DIR="$(cd "${MODEL_DIR}" 2>/dev/null && pwd || echo "${MODEL_DIR}")"
TRAIN_FILE="$(cd "$(dirname "${TRAIN_FILE}")" 2>/dev/null && echo "$(pwd)/$(basename "${TRAIN_FILE}")" || echo "${TRAIN_FILE}")"
IMAGE_ROOT="$(cd "${IMAGE_ROOT}" 2>/dev/null && pwd || echo "${IMAGE_ROOT}")"
LR_SCHEDULER_TYPE=linear
STOP_AFTER_STEPS=""
EPOCHS=2                                          # 训练轮数 (151k数据集建议1轮)
MAX_STEPS=""                                     # 可选：固定步数训练，设置后覆盖 epoch
BATCH_SIZE=6                                      # 每卡批大小（vGPU 32GB 可提升到6-8）
GRAD_ACC=6                                        # 梯度累积，等效全局批 = 36
LR=1.5e-5                                         # 初始学习率 (大数据集适当降低)
WARMUP_STEPS=800                                 # 预热步数（根据151k数据规模调整）
WEIGHT_DECAY=0.01                                 # 权重衰减
LOGGING_STEPS=10                                  # 日志打印频率
SAVE_STEPS=200                                    # checkpoint 保存频率
SAVE_TOTAL_LIMIT=100                               # 最多保留的 checkpoint 数量
SEED=42                                           # 随机种子
NUM_WORKERS=4                                     # DataLoader 工作进程数（消除 CPU 读图瓶颈）
PREFETCH_FACTOR=2                                 # DataLoader 预取因子（仅 num_workers > 0 生效）
ATTN_IMPL="sdpa"                                 # 使用 PyTorch SDPA，避免 flash-attn 编译
BF16_FLAG="--bf16"                               # vGPU 支持混合精度训练，启用以节省显存提升稳定性
FP16_FLAG=""                                     # 若需改为 FP16 可设置为 "--fp16" 并移除 BF16_FLAG
GRAD_CP_FLAG="--gradient_checkpointing"          # 开启梯度检查点节省显存
SMOKE_TEST_ARG=()
DEEPSPEED_CONFIG=""                              # 可选: 指向 DeepSpeed zero 配置文件，例如 scripts/zero3.json

usage() {
  cat <<'EOF'
Usage: run-training.sh [options]

Options:
  --model-dir PATH        Override model directory
  --train-file PATH       Override train JSONL file
  --image-root PATH       Override image root
  --output-dir PATH       Override output directory
  --lr-scheduler-type S   HF scheduler (default: linear)
  --stop-after-steps N    Save and stop without changing scheduler horizon
  --epochs N              Number of epochs (default: 2)
  --max-steps N           Fixed max training steps (overrides epochs when set)
  --batch-size N          Per-device train batch size
  --grad-acc N            Gradient accumulation steps
  --lr FLOAT              Learning rate
  --warmup-steps N        Warmup steps
  --weight-decay FLOAT    Weight decay
  --logging-steps N       Logging frequency
  --smoke-test            Record CUDA smoke metrics without saving checkpoints
  --save-steps N          Checkpoint save frequency
  --save-total-limit N    Number of checkpoints to keep
  --seed N                Random seed
  --num-workers N         DataLoader num_workers (default: 4)
  --prefetch-factor N     DataLoader prefetch_factor (default: 2)
  --attn-impl NAME        Attention implementation: sdpa|flash_attention_2|eager
  --bf16                  Enable BF16
  --fp16                  Enable FP16 (and disable BF16)
  --no-grad-checkpoint    Disable gradient checkpointing
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir)
      MODEL_DIR="$2"; shift 2 ;;
    --train-file)
      TRAIN_FILE="$2"; shift 2 ;;
    --image-root)
      IMAGE_ROOT="$2"; shift 2 ;;
    --output-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --lr-scheduler-type) LR_SCHEDULER_TYPE="$2"; shift 2 ;;
    --stop-after-steps) STOP_AFTER_STEPS="$2"; shift 2 ;;
    --epochs)
      EPOCHS="$2"; shift 2 ;;
    --max-steps)
      MAX_STEPS="$2"; shift 2 ;;
    --batch-size)
      BATCH_SIZE="$2"; shift 2 ;;
    --grad-acc)
      GRAD_ACC="$2"; shift 2 ;;
    --lr)
      LR="$2"; shift 2 ;;
    --warmup-steps)
      WARMUP_STEPS="$2"; shift 2 ;;
    --weight-decay)
      WEIGHT_DECAY="$2"; shift 2 ;;
    --logging-steps)
      LOGGING_STEPS="$2"; shift 2 ;;
    --save-steps)
      SAVE_STEPS="$2"; shift 2 ;;
    --save-total-limit)
      SAVE_TOTAL_LIMIT="$2"; shift 2 ;;
    --seed)
      SEED="$2"; shift 2 ;;
    --num-workers)
      NUM_WORKERS="$2"; shift 2 ;;
    --prefetch-factor)
      PREFETCH_FACTOR="$2"; shift 2 ;;
    --attn-impl)
      ATTN_IMPL="$2"; shift 2 ;;
    --bf16)
      BF16_FLAG="--bf16"; FP16_FLAG=""; shift ;;
    --fp16)
      FP16_FLAG="--fp16"; BF16_FLAG=""; shift ;;
    --smoke-test)
      SMOKE_TEST_ARG=(--smoke-test); shift ;;
    --no-grad-checkpoint)
      GRAD_CP_FLAG=""; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "未知参数: $1" >&2
      usage
      exit 1 ;;
  esac
done

# 若需要 DeepSpeed：取消下一行注释并设置配置文件路径
# DEEPSPEED_CONFIG="--deepspeed qwen3-official/qwen-vl-finetune/scripts/zero3.json"

# 检查模型目录是否存在
if [ ! -d "${MODEL_DIR}" ]; then
    echo "错误: 模型目录 ${MODEL_DIR} 不存在!"
    echo "请先运行 ../scripts/download/download_model.sh 脚本下载预训练模型"
    exit 1
fi

OUTPUT_DIR="$(mkdir -p "${OUTPUT_DIR}" && cd "${OUTPUT_DIR}" && pwd)"

MAX_STEPS_ARG=()
if [ -n "${MAX_STEPS}" ]; then
  MAX_STEPS_ARG=(--max_steps "${MAX_STEPS}")
fi

echo "================================================"
echo "Full-SFT 训练配置"
echo "================================================"
echo "模型目录: ${MODEL_DIR}"
echo "训练文件: ${TRAIN_FILE}"
echo "图像根目录: ${IMAGE_ROOT}"
echo "输出目录: ${OUTPUT_DIR}"
echo "训练轮数: ${EPOCHS}"
echo "最大步数: ${MAX_STEPS:-<disabled>}"
echo "批大小: ${BATCH_SIZE}"
echo "梯度累积: ${GRAD_ACC}"
echo "学习率: ${LR}"
echo "预热步数: ${WARMUP_STEPS}"
echo "权重衰减: ${WEIGHT_DECAY}"
echo "SEED: ${SEED}"
echo "DataLoader: num_workers=${NUM_WORKERS}, prefetch_factor=${PREFETCH_FACTOR}"
echo "================================================"

# ---------------------- 启动训练 ----------------------
SCHEDULE_ARGS=(--lr_scheduler_type "${LR_SCHEDULER_TYPE}")
if [[ -n "${STOP_AFTER_STEPS}" ]]; then
  SCHEDULE_ARGS+=(--stop_after_steps "${STOP_AFTER_STEPS}")
fi
"${PYTHON_BIN}" "${SCRIPT_DIR}/run-finetuning.py" \
  --model_name_or_path "${MODEL_DIR}" \
  --train_file "${TRAIN_FILE}" \
  --image_root "${IMAGE_ROOT}" \
  --output_dir "${OUTPUT_DIR}" \
  --num_train_epochs "${EPOCHS}" \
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
  ${MAX_STEPS_ARG[@]+"${MAX_STEPS_ARG[@]}"} \
  ${SMOKE_TEST_ARG[@]+"${SMOKE_TEST_ARG[@]}"} \
  ${BF16_FLAG} \
  ${FP16_FLAG} \
  ${GRAD_CP_FLAG} \
  ${DEEPSPEED_CONFIG}

# 完训即收紧磁盘：仅保留 checkpoint-${STOP_AFTER_STEPS} 推理权重（删中间 ckpt、根目录重复权重与 optimizer.pt）
if [[ ${#SMOKE_TEST_ARG[@]} -eq 0 && -n "${STOP_AFTER_STEPS}" ]]; then
  TARGET_CKPT="${OUTPUT_DIR}/checkpoint-${STOP_AFTER_STEPS}"
  if [[ -f "${TARGET_CKPT}/model.safetensors" || -f "${TARGET_CKPT}/model.safetensors.index.json" ]]; then
    for ckpt_dir in "${OUTPUT_DIR}"/checkpoint-*; do
      if [[ -d "${ckpt_dir}" && "$(basename "${ckpt_dir}")" != "checkpoint-${STOP_AFTER_STEPS}" ]]; then
        rm -rf "${ckpt_dir}"
      fi
    done
    rm -f "${OUTPUT_DIR}/model.safetensors" \
          "${OUTPUT_DIR}/model.safetensors.index.json" \
          "${OUTPUT_DIR}"/model-*-of-*.safetensors \
          "${TARGET_CKPT}/optimizer.pt" \
          "${TARGET_CKPT}/scheduler.pt" \
          "${TARGET_CKPT}/rng_state.pth"
  fi
fi
