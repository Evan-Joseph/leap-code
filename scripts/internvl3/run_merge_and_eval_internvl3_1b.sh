#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

if [ -n "${PYTHON_PATH:-}" ] && [ -x "${PYTHON_PATH}" ]; then
  :
elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
  PYTHON_PATH="${CONDA_PREFIX}/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_PATH="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_PATH="$(command -v python)"
else
  echo "No python executable found."
  exit 1
fi

BASE_MODEL_PATH="${BASE_MODEL_PATH:-$REPO_ROOT/models/InternVL3-1B-hf}"
LORA_PATH="${LORA_PATH:-}"
MERGED_MODEL_PATH="${MERGED_MODEL_PATH:-$REPO_ROOT/models/iv3_1b_merged}"
CONFIG_NAME="${CONFIG_NAME:-internvl3_1b_lora_merged}"
DATA_PATH="${DATA_PATH:-$REPO_ROOT/dataset/vlm_evaluation_v1.0}"
NUM_EPISODES="${NUM_EPISODES:-5}"
MAX_TASKS="${MAX_TASKS:-20}"
ADAPTER_TYPE="${ADAPTER_TYPE:-internvl}"
JSON_PARSE_MODE="${JSON_PARSE_MODE:-robust}"
FORCE_JSON_PROMPT="${FORCE_JSON_PROMPT:-1}"
IGNORE_FORMAT_ERROR="${IGNORE_FORMAT_ERROR:-0}"

if [ -z "$LORA_PATH" ]; then
  echo "Please set LORA_PATH, e.g.:"
  echo "  LORA_PATH=$REPO_ROOT/output_internvl3_1b_lora_a10/checkpoint-5000"
  exit 1
fi

echo "Merging adapter..."
"$PYTHON_PATH" "$REPO_ROOT/scripts/internvl3/merge_lora_adapter.py" \
  --base_model_path "$BASE_MODEL_PATH" \
  --lora_path "$LORA_PATH" \
  --output_path "$MERGED_MODEL_PATH" \
  --bf16

echo "Running all-dimension eval..."
MODEL_PATH="$MERGED_MODEL_PATH" \
CONFIG_NAME="$CONFIG_NAME" \
DATA_PATH="$DATA_PATH" \
NUM_EPISODES="$NUM_EPISODES" \
MAX_TASKS="$MAX_TASKS" \
ADAPTER_TYPE="$ADAPTER_TYPE" \
JSON_PARSE_MODE="$JSON_PARSE_MODE" \
FORCE_JSON_PROMPT="$FORCE_JSON_PROMPT" \
IGNORE_FORMAT_ERROR="$IGNORE_FORMAT_ERROR" \
PYTHON_PATH="$PYTHON_PATH" \
  bash "$REPO_ROOT/scripts/internvl3/run_eval_internvl3_1b_all_dims.sh"
