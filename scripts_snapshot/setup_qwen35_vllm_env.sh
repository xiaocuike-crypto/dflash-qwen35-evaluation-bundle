#!/usr/bin/env bash
# ============================================================
# Qwen3.5-27B-FP8 vLLM 环境一键搭建脚本
# 目标: 创建干净的 conda 环境 + 安装 vLLM ≥ 0.8.5
# 用法: bash scripts/setup_qwen35_vllm_env.sh
# ============================================================

set -euo pipefail

# ---------- 可配置参数 ----------
ENV_NAME="${QWEN35_ENV_NAME:-VLLM_Qwen35}"
PYTHON_VER="${QWEN35_PYTHON_VER:-3.12}"
VLLM_MIN_VER="${QWEN35_VLLM_MIN_VER:-0.8.5}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
MODEL_DIR="$PROJECT_DIR/models/Qwen3.5-27B-FP8"

# ---------- 颜色输出 ----------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${GREEN}[✓]${NC} $*"; }
warn()  { echo -e "${YELLOW}[!]${NC} $*"; }
err()   { echo -e "${RED}[✗]${NC} $*" >&2; }

# ---------- 前置检查 ----------
echo "=========================================="
echo "  Qwen3.5-27B-FP8 vLLM 环境搭建"
echo "=========================================="

# 1. 检查 conda
if ! command -v conda &>/dev/null; then
    err "未找到 conda 命令，请先安装 Miniconda/Anaconda"
    exit 1
fi
info "conda 已找到: $(conda --version)"

# 2. 检查 nvidia-smi
if ! command -v nvidia-smi &>/dev/null; then
    err "未找到 nvidia-smi，请确认 NVIDIA 驱动已安装"
    exit 1
fi

CUDA_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
info "NVIDIA Driver: $CUDA_VER"

# 3. 检查模型目录
if [[ ! -d "$MODEL_DIR" ]]; then
    err "模型目录不存在: $MODEL_DIR"
    err "请先下载 Qwen3.5-27B-FP8 模型"
    exit 1
fi
info "模型目录已确认: $MODEL_DIR"

# ---------- 创建 conda 环境 ----------
echo ""
echo "=========================================="
echo "  步骤 1: 创建 conda 环境"
echo "=========================================="

# 初始化 conda（确保 conda activate 在脚本中可用）
eval "$(conda shell.bash hook)"

if conda env list | grep -qw "$ENV_NAME"; then
    warn "环境 '$ENV_NAME' 已存在"
    read -rp "  是否删除重建？[y/N] " answer
    if [[ "$answer" =~ ^[Yy]$ ]]; then
        info "正在删除旧环境..."
        conda env remove -n "$ENV_NAME" -y
    else
        info "复用现有环境"
    fi
fi

if ! conda env list | grep -qw "$ENV_NAME"; then
    info "正在创建环境 '$ENV_NAME' (Python $PYTHON_VER)..."
    conda create -n "$ENV_NAME" python="$PYTHON_VER" -y
fi

conda activate "$ENV_NAME"
info "已激活环境: $ENV_NAME ($(python --version))"

# ---------- 安装 vLLM ----------
echo ""
echo "=========================================="
echo "  步骤 2: 安装 vLLM 及依赖"
echo "=========================================="

info "升级 pip / setuptools / wheel..."
python -m pip install --upgrade pip setuptools wheel -q

info "安装 vLLM >= $VLLM_MIN_VER ..."
pip install "vllm>=$VLLM_MIN_VER" -q

# ---------- 验证安装 ----------
echo ""
echo "=========================================="
echo "  步骤 3: 验证安装"
echo "=========================================="

# 3a. vLLM 版本
VLLM_VER=$(python -c "import vllm; print(vllm.__version__)" 2>/dev/null) || {
    err "vLLM 导入失败！"
    exit 1
}
info "vLLM 版本: $VLLM_VER"

# 3b. Qwen3.5 模型支持
if python -c "from vllm.model_executor.models.qwen3_5 import *" 2>/dev/null; then
    info "Qwen3.5 模型支持: ✅ (native vLLM)"
elif python -c "from transformers.models.qwen3_5 import *" 2>/dev/null; then
    info "Qwen3.5 模型支持: ✅ (via transformers backend)"
    warn "建议使用 vLLM native 支持以获得最佳性能"
else
    err "当前 vLLM 版本不支持 Qwen3.5 模型架构"
    err "请尝试: pip install vllm --pre --upgrade"
    exit 1
fi

# 3c. GPU 检测
GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null) || GPU_COUNT=0
if [[ "$GPU_COUNT" -ge 2 ]]; then
    info "GPU 数量: $GPU_COUNT (支持 TP=2)"
elif [[ "$GPU_COUNT" -eq 1 ]]; then
    warn "GPU 数量: 1 (将使用 TP=1，需修改启动脚本)"
else
    err "未检测到 GPU！"
    exit 1
fi

# ---------- 完成 ----------
echo ""
echo "=========================================="
echo -e "  ${GREEN}✅ 环境搭建完成！${NC}"
echo "=========================================="
echo ""
echo "  环境名称:   $ENV_NAME"
echo "  Python:      $(python --version)"
echo "  vLLM:        $VLLM_VER"
echo "  GPU 数量:    $GPU_COUNT"
echo "  模型路径:    $MODEL_DIR"
echo ""
echo "  激活环境:    conda activate $ENV_NAME"
echo "  启动服务:    bash $SCRIPT_DIR/start_qwen35.sh"
echo ""
