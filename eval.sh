#!/bin/bash

# Leap-Code Evaluation Master Launcher
# Usage: bash eval.sh <model_key>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHELL_DIR="${SCRIPT_DIR}/scripts/shell"
MODEL_KEY="${1:-}"

if [ -z "${MODEL_KEY}" ]; then
    echo "Usage: bash eval.sh {internvl|minicpm|qwen3_2b|qwen3_2b_0shot|qwen3_2b_batch|qwen3_2b_1shot|qwen2_2b|qwen2.5_3b|monitor}"
    exit 1
fi

run_shell_script() {
    local script_name="$1"
    local script_path="${SHELL_DIR}/${script_name}"
    if [ ! -f "${script_path}" ]; then
        echo "错误: 启动脚本不存在 -> ${script_path}"
        exit 1
    fi
    bash "${script_path}"
}

detect_python() {
    if [ -n "${PYTHON_PATH:-}" ] && [ -x "${PYTHON_PATH}" ]; then
        echo "${PYTHON_PATH}"
        return
    fi
    if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
        echo "${CONDA_PREFIX}/bin/python"
        return
    fi
    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return
    fi
    if command -v python >/dev/null 2>&1; then
        command -v python
        return
    fi
    echo ""
}

case $MODEL_KEY in
    "qwen3_2b_0shot"|"qwen3_2b"|"qwen3_2b_batch")
        run_shell_script "eval_qwen3_2b_0shot_parallel.sh"
        ;;
    "qwen3_2b_1shot")
        run_shell_script "eval_qwen3_2b_1shot_batch.sh"
        ;;
    "qwen3_4b")
        echo "错误: 当前仓库未提供 qwen3_4b 对应的 shell 启动脚本。"
        exit 1
        ;;
    "internvl")
        run_shell_script "eval_internvl2.5_2b_0shot_parallel.sh"
        ;;
    "minicpm")
        run_shell_script "eval_minicpm_v2.6_0shot_4bit_parallel.sh"
        ;;
    "qwen2_2b")
        run_shell_script "eval_qwen2_2b_0shot_parallel.sh"
        ;;
    "qwen2.5_3b")
        run_shell_script "eval_qwen2.5_3b_0shot_parallel.sh"
        ;;
    "deepseek")
        echo "错误: 当前仓库未提供 deepseek 对应的 shell 启动脚本。"
        exit 1
        ;;
    "monitor")
        PYTHON_BIN="$(detect_python)"
        if [ -z "${PYTHON_BIN}" ]; then
            echo "错误: 未找到可用的 Python 解释器。"
            exit 1
        fi
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/utils/monitor_evaluation.py"
        ;;
    *)
        echo "Usage: bash eval.sh {internvl|minicpm|qwen3_2b|qwen3_2b_0shot|qwen3_2b_batch|qwen3_2b_1shot|qwen2_2b|qwen2.5_3b|monitor}"
        exit 1
        ;;
esac
