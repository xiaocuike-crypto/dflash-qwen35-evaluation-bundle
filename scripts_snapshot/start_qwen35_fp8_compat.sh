#!/bin/bash
# Qwen3.5-27B-FP8 vLLM 启动脚本 (单卡极速优化版)
# 目标:
# - 默认无缝替换现有 MiniMax-M2.5 服务
# - 保留多模态能力
# - 单卡 TP=1 + FP8 KV cache，最大化推理速度
# - 262K 全量上下文，单卡 96GB 绰绰有余

set -euo pipefail

# 1. 核心加速环境变量
export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM:-0}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SAFETENSORS_FAST_GPU="${SAFETENSORS_FAST_GPU:-1}"

# 2. NCCL / 工作站兼容性设置
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

MODEL_DIR="${QWEN35_MODEL_DIR:-$PROJECT_DIR/models/Qwen3.5-27B-FP8}"
SERVED_MODEL_NAME="${QWEN35_SERVED_MODEL_NAME:-MiniMax-M2.5}"
PORT="${QWEN35_PORT:-8000}"
TP_SIZE="${QWEN35_TP_SIZE:-1}"
MAX_MODEL_LEN="${QWEN35_MAX_MODEL_LEN:-262144}"
GPU_MEMORY_UTILIZATION="${QWEN35_GPU_MEMORY_UTILIZATION:-0.92}"
MAX_NUM_SEQS="${QWEN35_MAX_NUM_SEQS:-16}"
ENABLE_THINKING="${QWEN35_ENABLE_THINKING:-false}"
ENABLE_TOOLS="${QWEN35_ENABLE_TOOLS:-true}"
ENABLE_MTP="${QWEN35_ENABLE_MTP:-false}"
MTP_METHOD="${QWEN35_MTP_METHOD:-qwen3_5_mtp}"
MTP_NUM_SPECULATIVE_TOKENS="${QWEN35_MTP_NUM_SPECULATIVE_TOKENS:-2}"
ENABLE_DFLASH="${QWEN35_ENABLE_DFLASH:-false}"
DFLASH_NUM_SPECULATIVE_TOKENS="${QWEN35_DFLASH_NUM_SPECULATIVE_TOKENS:-15}"
LANGUAGE_MODEL_ONLY="${QWEN35_LANGUAGE_MODEL_ONLY:-false}"
MODEL_IMPL="${QWEN35_MODEL_IMPL:-auto}"
MM_ENCODER_TP_MODE="${QWEN35_MM_ENCODER_TP_MODE:-data}"
MM_PROCESSOR_CACHE_TYPE="${QWEN35_MM_PROCESSOR_CACHE_TYPE:-shm}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${QWEN35_MAX_CUDAGRAPH_CAPTURE_SIZE:-128}"
KV_CACHE_DTYPE="${QWEN35_KV_CACHE_DTYPE:-auto}"
ATTENTION_BACKEND="${QWEN35_ATTENTION_BACKEND:-}"
LIMIT_MM_PER_PROMPT="${QWEN35_LIMIT_MM_PER_PROMPT:-}"
MEDIA_IO_KWARGS="${QWEN35_MEDIA_IO_KWARGS:-}"
MAX_NUM_BATCHED_TOKENS="${QWEN35_MAX_NUM_BATCHED_TOKENS:-}"
LOCAL_DFLASH_MODEL_DIR="${QWEN35_LOCAL_DFLASH_MODEL_DIR:-$PROJECT_DIR/models/Qwen3.5-27B-DFlash}"
DFLASH_MODEL="${QWEN35_DFLASH_MODEL:-}"

if [[ -z "$DFLASH_MODEL" ]]; then
    if [[ -d "$LOCAL_DFLASH_MODEL_DIR" ]]; then
        DFLASH_MODEL="$LOCAL_DFLASH_MODEL_DIR"
    else
        DFLASH_MODEL="z-lab/Qwen3.5-27B-DFlash"
    fi
fi

DFLASH_DRAFT_TP_SIZE="${QWEN35_DFLASH_DRAFT_TP_SIZE:-$TP_SIZE}"

if [[ "$ENABLE_DFLASH" == "true" && -z "$ATTENTION_BACKEND" ]]; then
    ATTENTION_BACKEND="flash_attn"
fi

if [[ "$ENABLE_DFLASH" == "true" && -z "$MAX_NUM_BATCHED_TOKENS" ]]; then
    MAX_NUM_BATCHED_TOKENS="32768"
fi

if [[ ! -d "$MODEL_DIR" ]]; then
    echo "❌ 模型目录不存在: $MODEL_DIR"
    exit 1
fi

if ! QWEN35_MODEL_IMPL="$MODEL_IMPL" python - <<'PY'
import importlib.util
import os
import sys

missing = []

model_impl = os.environ.get("QWEN35_MODEL_IMPL", "auto")
if model_impl == "transformers":
    if importlib.util.find_spec("transformers.models.qwen3_5") is None:
        missing.append("transformers.models.qwen3_5")
    if importlib.util.find_spec("vllm.model_executor.models.transformers") is None:
        missing.append("vllm.model_executor.models.transformers")
else:
    if importlib.util.find_spec("vllm.model_executor.models.qwen3_5") is None:
        missing.append("vllm.model_executor.models.qwen3_5")

if missing:
    print("❌ 当前环境不支持 Qwen3.5:", ", ".join(missing))
    if model_impl == "transformers":
        print("   需要支持 Qwen3.5 的 transformers 版本。")
    else:
        print("   需要带 Qwen3.5 支持的 vLLM nightly / main branch 环境。")
    sys.exit(1)
PY
then
    exit 1
fi

validate_bool() {
    local name="$1"
    local value="$2"
    case "$value" in
        true|false)
            ;;
        *)
            echo "❌ ${name} 只能是 true 或 false，当前值: ${value}"
            exit 1
            ;;
    esac
}

validate_bool "QWEN35_ENABLE_THINKING" "$ENABLE_THINKING"
validate_bool "QWEN35_ENABLE_TOOLS" "$ENABLE_TOOLS"
validate_bool "QWEN35_ENABLE_MTP" "$ENABLE_MTP"
validate_bool "QWEN35_ENABLE_DFLASH" "$ENABLE_DFLASH"
validate_bool "QWEN35_LANGUAGE_MODEL_ONLY" "$LANGUAGE_MODEL_ONLY"

if [[ "$ENABLE_MTP" == "true" && "$ENABLE_DFLASH" == "true" ]]; then
    echo "❌ QWEN35_ENABLE_MTP 与 QWEN35_ENABLE_DFLASH 不能同时开启"
    exit 1
fi

DEFAULT_CHAT_TEMPLATE_KWARGS="{\"enable_thinking\": ${ENABLE_THINKING}}"
MTP_SPECULATIVE_CONFIG="{\"method\":\"${MTP_METHOD}\",\"num_speculative_tokens\":${MTP_NUM_SPECULATIVE_TOKENS}}"
DFLASH_SPECULATIVE_CONFIG="{\"method\":\"dflash\",\"model\":\"${DFLASH_MODEL}\",\"num_speculative_tokens\":${DFLASH_NUM_SPECULATIVE_TOKENS},\"draft_tensor_parallel_size\":${DFLASH_DRAFT_TP_SIZE}}"

if [[ "$ENABLE_DFLASH" == "true" ]]; then
    if ! ATTENTION_BACKEND="$ATTENTION_BACKEND" python - <<'PY'
import importlib.util
import os
import sys

missing = []

if importlib.util.find_spec("vllm.model_executor.models.qwen3_dflash") is None:
    missing.append("vllm.model_executor.models.qwen3_dflash")

backend = os.environ.get("ATTENTION_BACKEND", "")
if backend == "flash_attn" and importlib.util.find_spec("vllm.vllm_flash_attn") is None:
    missing.append("vllm.vllm_flash_attn")

if missing:
    print("❌ 当前环境缺少 DFlash 所需组件:", ", ".join(missing))
    sys.exit(1)
PY
    then
        exit 1
    fi
fi

echo "🚀 正在启动 Qwen3.5-27B-FP8 (vLLM, MiniMax 兼容模式)..."
echo "  模型目录: $MODEL_DIR"
echo "  对外模型名: $SERVED_MODEL_NAME"
echo "  地址: http://127.0.0.1:${PORT}/v1"
echo "  Tensor Parallel: $TP_SIZE"
echo "  Max Model Len: $MAX_MODEL_LEN"
echo "  GPU Memory Utilization: $GPU_MEMORY_UTILIZATION"
echo "  Max Num Seqs: $MAX_NUM_SEQS"
echo "  Thinking 默认开启: $ENABLE_THINKING"
echo "  Tools: $ENABLE_TOOLS"
echo "  MTP: $ENABLE_MTP"
echo "  DFlash: $ENABLE_DFLASH"
echo "  Language Model Only: $LANGUAGE_MODEL_ONLY"
echo "  Model Impl: $MODEL_IMPL"
echo "  多模态: 启用"

if [[ "$ENABLE_DFLASH" == "true" ]]; then
    echo "  Draft Model: $DFLASH_MODEL"
    echo "  Draft TP Size: $DFLASH_DRAFT_TP_SIZE"
    echo "  DFlash Spec Tokens: $DFLASH_NUM_SPECULATIVE_TOKENS"
fi

args=(
    python -m vllm.entrypoints.openai.api_server
    --model "$MODEL_DIR"
    --served-model-name "$SERVED_MODEL_NAME"
    --model-impl "$MODEL_IMPL"
    --tensor-parallel-size "$TP_SIZE"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --host 0.0.0.0
    --port "$PORT"
    --max-model-len "$MAX_MODEL_LEN"
    --trust-remote-code
    --enable-prefix-caching
    --reasoning-parser qwen3
    --default-chat-template-kwargs "$DEFAULT_CHAT_TEMPLATE_KWARGS"
    --mm-encoder-tp-mode "$MM_ENCODER_TP_MODE"
    --mm-processor-cache-type "$MM_PROCESSOR_CACHE_TYPE"
    --max-num-seqs "$MAX_NUM_SEQS"
    --kv-cache-dtype "$KV_CACHE_DTYPE"
    --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE"
    --compilation-config '{"cudagraph_mode": "PIECEWISE"}'
)

if [[ "$ENABLE_TOOLS" == "true" ]]; then
    args+=(--enable-auto-tool-choice --tool-call-parser qwen3_coder)
fi

if [[ "$ENABLE_DFLASH" == "true" ]]; then
    args+=(--speculative-config "$DFLASH_SPECULATIVE_CONFIG")
elif [[ "$ENABLE_MTP" == "true" ]]; then
    args+=(--speculative-config "$MTP_SPECULATIVE_CONFIG")
fi

if [[ "$LANGUAGE_MODEL_ONLY" == "true" ]]; then
    args+=(--language-model-only)
fi

if [[ -n "$ATTENTION_BACKEND" ]]; then
    args+=(--attention-backend "$ATTENTION_BACKEND")
fi

if [[ -n "$MAX_NUM_BATCHED_TOKENS" ]]; then
    args+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi

if [[ -n "$LIMIT_MM_PER_PROMPT" ]]; then
    args+=(--limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT")
fi

if [[ -n "$MEDIA_IO_KWARGS" ]]; then
    args+=(--media-io-kwargs "$MEDIA_IO_KWARGS")
fi

exec "${args[@]}"
