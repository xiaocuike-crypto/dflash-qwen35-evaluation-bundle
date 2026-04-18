#!/bin/bash
# Qwen3.5-27B-FP8 启动入口（单卡极速模式，自动激活 conda 环境）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${QWEN35_ENV_NAME:-VLLM_Qwen35}"
LEGACY_ENV_NAME="qwen35-vllm"

# 激活 conda 环境
eval "$(conda shell.bash hook)"

if [[ -z "${QWEN35_ENV_NAME:-}" ]] && ! conda env list | grep -qw "$ENV_NAME"; then
    if conda env list | grep -qw "$LEGACY_ENV_NAME"; then
        ENV_NAME="$LEGACY_ENV_NAME"
    fi
fi

if ! conda env list | grep -qw "$ENV_NAME"; then
    echo "❌ conda 环境 '$ENV_NAME' 不存在"
    echo "   请先运行: bash $SCRIPT_DIR/setup_qwen35_vllm_env.sh"
    exit 1
fi

conda activate "$ENV_NAME"
echo "✅ 已激活 conda 环境: $ENV_NAME ($(python --version))"

# 单卡模式：绑定 GPU 0，消除 PCIe 跨卡通信开销
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
echo "🎯 使用 GPU: $CUDA_VISIBLE_DEVICES"

exec bash "$SCRIPT_DIR/start_qwen35_fp8_compat.sh" "$@"
