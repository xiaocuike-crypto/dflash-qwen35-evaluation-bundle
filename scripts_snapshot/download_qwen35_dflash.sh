#!/bin/bash
# 下载 Qwen3.5-27B 对应的 DFlash draft model

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

DOWNLOAD_ENV_NAME="${QWEN35_DOWNLOAD_ENV_NAME:-VLLM_Qwen35}"
MODEL_NAME="${QWEN35_DFLASH_MODEL_REPO:-z-lab/Qwen3.5-27B-DFlash}"
TARGET_DIR="${QWEN35_DFLASH_TARGET_DIR:-$PROJECT_DIR/models/Qwen3.5-27B-DFlash}"

eval "$(conda shell.bash hook)"
conda activate "$DOWNLOAD_ENV_NAME"

python - <<PY
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("huggingface_hub") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
PY

echo "=========================================="
echo "  下载 Qwen3.5-27B DFlash Draft Model"
echo "=========================================="
echo "  环境:   $DOWNLOAD_ENV_NAME"
echo "  模型:   $MODEL_NAME"
echo "  目标:   $TARGET_DIR"
echo "=========================================="

python - <<PY
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="${MODEL_NAME}",
    local_dir="${TARGET_DIR}",
    local_dir_use_symlinks=False,
    resume_download=True,
)

print("✅ 下载完成:", "${TARGET_DIR}")
PY

echo ""
echo "✅ draft model 已准备好"
echo "   启动命令: bash $SCRIPT_DIR/start_qwen35_dflash.sh"
