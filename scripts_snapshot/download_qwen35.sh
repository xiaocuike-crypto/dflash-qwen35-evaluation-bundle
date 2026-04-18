#!/bin/bash
# ============================================================
# 从魔塔社区（ModelScope）下载 Qwen3.5-27B (BF16 全精度)
# ============================================================
# RTX Pro 6000 Blackwell x2 (192GB 显存) → 无需量化
# 目标路径: ~/001Projects/3001MutiAgent/models/Qwen3.5-27B
# 模型大小: ~54GB
# ============================================================

set -e

eval "$(conda shell.bash hook)"
conda activate Gstack

pip install modelscope -q 2>/dev/null

TARGET_DIR="$HOME/001Projects/3001MutiAgent/models"
MODEL_NAME="Qwen/Qwen3.5-27B"

echo "=========================================="
echo "  下载 Qwen3.5-27B (BF16 全精度)"
echo "=========================================="
echo "  来源:   魔塔社区 (ModelScope)"
echo "  模型:   $MODEL_NAME"
echo "  精度:   BF16 全精度（无量化，最佳质量）"
echo "  大小:   ~54GB"
echo "  目标:   $TARGET_DIR/Qwen3.5-27B"
echo "=========================================="

python3 -c "
from modelscope import snapshot_download
snapshot_download(
    '${MODEL_NAME}',
    local_dir='${TARGET_DIR}/Qwen3.5-27B',
    local_dir_use_symlinks=False
)
print('✅ 下载完成！')
"

echo ""
echo "✅ 模型已下载到: $TARGET_DIR/Qwen3.5-27B"
echo "   接下來请运行: bash ~/001Projects/3001MutiAgent/scripts/start_qwen35.sh"
