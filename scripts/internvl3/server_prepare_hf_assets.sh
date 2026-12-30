#!/usr/bin/env bash
set -euo pipefail

# Asset-only bootstrap for fresh GPU servers:
# - optional academic acceleration proxy
# - install python3/pip + huggingface_hub CLI
# - download InternVL3-1B model + LEAP processed dataset
# This script intentionally does NOT create training environments.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

source /etc/network_turbo >/dev/null 2>&1 || true

ASSET_ROOT="${ASSET_ROOT:-${LEAP_SERVER_ROOT:-./server_workspace}/LEAP_assets}"
MODEL_REPO="${MODEL_REPO:-OpenGVLab/InternVL3-1B-hf}"
DATASET_REPO="${DATASET_REPO:-EvanSirius/leap-agibot-processed}"
MODEL_DIR="${MODEL_DIR:-$ASSET_ROOT/models/InternVL3-1B-hf}"
DATASET_DIR="${DATASET_DIR:-$ASSET_ROOT/data/leap-agibot-processed}"
HF_BIN="${HF_BIN:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --asset-root) ASSET_ROOT="$2"; shift 2 ;;
    --model-repo) MODEL_REPO="$2"; shift 2 ;;
    --dataset-repo) DATASET_REPO="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --hf-endpoint) export HF_ENDPOINT="$2"; shift 2 ;;
    -h|--help)
      cat <<'EOF'
Usage: server_prepare_hf_assets.sh [options]
  --asset-root PATH         Root directory for model/data assets
  --model-repo REPO         HF model repo id (default: OpenGVLab/InternVL3-1B-hf)
  --dataset-repo REPO       HF dataset repo id (default: EvanSirius/leap-agibot-processed)
  --model-dir PATH          Model download directory
  --dataset-dir PATH        Dataset download directory
  --hf-endpoint URL         Optional HF endpoint override

Environment variables:
  HF_TOKEN                  Optional token for private/gated repos
  HF_BIN                    Force command path (`hf` or `huggingface-cli`)
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

if ! command -v python3 >/dev/null 2>&1; then
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-pip python3-venv
fi

if ! python3 -m pip --version >/dev/null 2>&1; then
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y python3-pip
fi

if [ -z "$HF_BIN" ]; then
  if command -v hf >/dev/null 2>&1; then
    HF_BIN="$(command -v hf)"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_BIN="$(command -v huggingface-cli)"
  fi
fi

if [ -z "$HF_BIN" ]; then
  python3 -m pip install --upgrade pip
  python3 -m pip install --upgrade "huggingface_hub[cli]"
  if command -v hf >/dev/null 2>&1; then
    HF_BIN="$(command -v hf)"
  else
    HF_BIN="$(command -v huggingface-cli)"
  fi
fi

mkdir -p "$ASSET_ROOT" "$(dirname "$MODEL_DIR")" "$(dirname "$DATASET_DIR")"

if [ -n "${HF_TOKEN:-}" ]; then
  "$HF_BIN" auth login --token "$HF_TOKEN"
fi

echo "========================================="
echo "HF asset preparation"
echo "========================================="
echo "HF_BIN=$HF_BIN"
echo "HF_ENDPOINT=${HF_ENDPOINT:-<default>}"
echo "MODEL_REPO=$MODEL_REPO"
echo "MODEL_DIR=$MODEL_DIR"
echo "DATASET_REPO=$DATASET_REPO"
echo "DATASET_DIR=$DATASET_DIR"
echo "========================================="

"$HF_BIN" download "$MODEL_REPO" \
  --repo-type model \
  --local-dir "$MODEL_DIR" \
  --local-dir-use-symlinks False

"$HF_BIN" download "$DATASET_REPO" \
  --repo-type dataset \
  --local-dir "$DATASET_DIR" \
  --local-dir-use-symlinks False

echo
echo "[Done] Downloaded assets:"
du -sh "$MODEL_DIR" "$DATASET_DIR" 2>/dev/null || true
echo
echo "[Hint] Suggested LEAP paths:"
echo "  MODEL_PATH=$MODEL_DIR"
echo "  TRAIN_FILE=$DATASET_DIR/train_151230.jsonl"
echo "  IMAGE_ROOT=$DATASET_DIR"
