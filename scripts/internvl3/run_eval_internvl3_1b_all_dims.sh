#!/usr/bin/env bash
set -euo pipefail

# Evaluate an InternVL3-1B HF model across all 6 dimensions
# using the existing VLABench pipeline without changing old scripts.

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

MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/models/InternVL3-1B-hf}"
CONFIG_NAME="${CONFIG_NAME:-internvl3_1b_0shot}"
RESULT_DIR="${RESULT_DIR:-$REPO_ROOT/results/evals/vlabench/open_source/zero_shot_full/internvl3_1b}"
DATA_PATH="${DATA_PATH:-$REPO_ROOT/dataset/vlm_evaluation_v1.0}"
NUM_EPISODES="${NUM_EPISODES:-5}"
MAX_TASKS="${MAX_TASKS:-20}"
MODEL_ALIAS="${MODEL_ALIAS:-iv3hf_eval_model}"
ADAPTER_TYPE="${ADAPTER_TYPE:-internvl}"
JSON_PARSE_MODE="${JSON_PARSE_MODE:-robust}"
FORCE_JSON_PROMPT="${FORCE_JSON_PROMPT:-1}"
IGNORE_FORMAT_ERROR="${IGNORE_FORMAT_ERROR:-0}"

TMP_MODEL_ROOT="$REPO_ROOT/.tmp_eval_models"
TMP_MODEL_PATH="$TMP_MODEL_ROOT/$MODEL_ALIAS"
mkdir -p "$TMP_MODEL_ROOT"
rm -rf "$TMP_MODEL_PATH"
ln -s "$MODEL_PATH" "$TMP_MODEL_PATH"

cleanup() {
  rm -rf "$TMP_MODEL_PATH"
}
trap cleanup EXIT

mkdir -p "$RESULT_DIR"

DIMS=("M&T" "CommonSense" "Semantic" "Spatial" "PhysicsLaw" "Complex")

echo "========================================="
echo "InternVL3-1B evaluation (all dimensions)"
echo "========================================="
echo "MODEL_PATH=$MODEL_PATH"
echo "TMP_MODEL_PATH=$TMP_MODEL_PATH"
echo "RESULT_DIR=$RESULT_DIR"
echo "DATA_PATH=$DATA_PATH"
echo "NUM_EPISODES=$NUM_EPISODES MAX_TASKS=$MAX_TASKS"
echo "ADAPTER_TYPE=$ADAPTER_TYPE"
echo "JSON_PARSE_MODE=$JSON_PARSE_MODE FORCE_JSON_PROMPT=$FORCE_JSON_PROMPT IGNORE_FORMAT_ERROR=$IGNORE_FORMAT_ERROR"
echo "========================================="

for dim in "${DIMS[@]}"; do
  echo ""
  echo ">>> Evaluating dimension: $dim"
  EXTRA_ARGS=()
  if [ "$FORCE_JSON_PROMPT" = "1" ]; then
    EXTRA_ARGS+=(--force_json_prompt)
  fi
  if [ "$IGNORE_FORMAT_ERROR" = "1" ]; then
    EXTRA_ARGS+=(--ignore_format_error)
  fi

  "$PYTHON_PATH" "$REPO_ROOT/scripts/evaluation/run_vlm_evaluation.py" \
    --model_path "$TMP_MODEL_PATH" \
    --adapter_type "$ADAPTER_TYPE" \
    --json_parse_mode "$JSON_PARSE_MODE" \
    --dimension "$dim" \
    --num_episodes "$NUM_EPISODES" \
    --max_tasks "$MAX_TASKS" \
    --data_path "$DATA_PATH" \
    --output_dir "$RESULT_DIR" \
    "${EXTRA_ARGS[@]}"
done

echo ""
echo "Done. Results saved under: $RESULT_DIR"
