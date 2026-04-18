#!/usr/bin/env python3
"""
Qwen3.5-27B-FP8 推理性能基准测试
==================================
测试 1~8 并发下的推理速度，输出关键指标：
  - TTFT (Time To First Token) 首 token 延迟
  - 总延迟 (End-to-End Latency)
  - 单请求吞吐 (tokens/s per request)
  - 聚合吞吐 (total tokens/s across all concurrent requests)

用法:
  conda activate VLLM_Qwen35
  python scripts/bench_qwen35.py                          # 默认参数
  python scripts/bench_qwen35.py --max-concurrency 16     # 测试到 16 并发
  python scripts/bench_qwen35.py --base-url http://host:8000/v1  # 自定义地址
"""

import argparse
import asyncio
import json
import time
import sys
import statistics
from dataclasses import dataclass, field

try:
    import aiohttp
except ImportError:
    print("正在安装 aiohttp...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "aiohttp", "-q"])
    import aiohttp


# ────────────────────── 配置 ──────────────────────

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "MiniMax-M2.5"  # served-model-name（兼容模式）

# 多样化的测试 prompt，涵盖不同复杂度
TEST_PROMPTS = [
    {"role": "user", "content": "用三句话解释量子纠缠。"},
    {"role": "user", "content": "Write a Python function to find the longest common subsequence of two strings. Include type hints and a docstring."},
    {"role": "user", "content": "列出五个提高团队协作效率的方法，每个方法简要说明原因。"},
    {"role": "user", "content": "Explain the difference between TCP and UDP protocols. Be concise."},
    {"role": "user", "content": "写一首关于春天的五言绝句，并逐句解释意境。"},
    {"role": "user", "content": "What are the key differences between REST and GraphQL? Give 3 pros and cons for each."},
    {"role": "user", "content": "用 JavaScript 实现一个简单的 Promise.all，要求处理错误情况。"},
    {"role": "user", "content": "Describe the CAP theorem in distributed systems and give a real-world example for each trade-off."},
]

MAX_TOKENS = 512  # 每次请求最大生成 token 数


# ────────────────────── 数据结构 ──────────────────────

@dataclass
class RequestResult:
    """单次请求的测量结果"""
    prompt_index: int
    ttft_ms: float          # 首 token 延迟 (ms)
    total_latency_ms: float # 端到端延迟 (ms)
    output_tokens: int      # 生成 token 数
    tokens_per_sec: float   # 单请求吞吐
    success: bool = True
    error: str = ""


@dataclass
class ConcurrencyResult:
    """某个并发度的汇总结果"""
    concurrency: int
    results: list = field(default_factory=list)

    @property
    def successful(self):
        return [r for r in self.results if r.success]

    @property
    def avg_ttft_ms(self):
        vals = [r.ttft_ms for r in self.successful]
        return statistics.mean(vals) if vals else 0

    @property
    def p50_ttft_ms(self):
        vals = sorted([r.ttft_ms for r in self.successful])
        return statistics.median(vals) if vals else 0

    @property
    def p99_ttft_ms(self):
        vals = sorted([r.ttft_ms for r in self.successful])
        if not vals:
            return 0
        idx = max(0, int(len(vals) * 0.99) - 1)
        return vals[idx]

    @property
    def avg_latency_ms(self):
        vals = [r.total_latency_ms for r in self.successful]
        return statistics.mean(vals) if vals else 0

    @property
    def avg_tokens_per_sec(self):
        vals = [r.tokens_per_sec for r in self.successful]
        return statistics.mean(vals) if vals else 0

    @property
    def total_tokens(self):
        return sum(r.output_tokens for r in self.successful)

    @property
    def wall_time_sec(self):
        """所有请求的实际墙钟时间 (从第一个开始到最后一个结束)"""
        if not self.successful:
            return 0
        return max(r.total_latency_ms for r in self.successful) / 1000

    @property
    def aggregate_tps(self):
        """聚合吞吐: 总 token 数 / 墙钟时间"""
        wt = self.wall_time_sec
        return self.total_tokens / wt if wt > 0 else 0

    @property
    def success_rate(self):
        return len(self.successful) / len(self.results) * 100 if self.results else 0


# ────────────────────── 核心测试逻辑 ──────────────────────

async def send_streaming_request(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt_index: int,
) -> RequestResult:
    """发送单个流式请求并测量指标"""
    prompt = TEST_PROMPTS[prompt_index % len(TEST_PROMPTS)]

    payload = {
        "model": model,
        "messages": [prompt],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.7,
        "stream": True,
    }

    t_start = time.perf_counter()
    t_first_token = None
    output_tokens = 0
    collected_text = ""

    try:
        async with session.post(
            f"{base_url}/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=120),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return RequestResult(
                    prompt_index=prompt_index,
                    ttft_ms=0, total_latency_ms=0,
                    output_tokens=0, tokens_per_sec=0,
                    success=False, error=f"HTTP {resp.status}: {body[:200]}",
                )

            async for line in resp.content:
                line = line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                choices = chunk.get("choices", [])
                if not choices:
                    continue

                delta = choices[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                    output_tokens += 1  # 近似：每个 SSE chunk ≈ 1 token
                    collected_text += content

    except asyncio.TimeoutError:
        return RequestResult(
            prompt_index=prompt_index,
            ttft_ms=0, total_latency_ms=0,
            output_tokens=0, tokens_per_sec=0,
            success=False, error="请求超时 (120s)",
        )
    except Exception as e:
        return RequestResult(
            prompt_index=prompt_index,
            ttft_ms=0, total_latency_ms=0,
            output_tokens=0, tokens_per_sec=0,
            success=False, error=str(e)[:200],
        )

    t_end = time.perf_counter()

    ttft_ms = (t_first_token - t_start) * 1000 if t_first_token else 0
    total_latency_ms = (t_end - t_start) * 1000
    # 生成阶段的 tps（排除 TTFT）
    gen_time_sec = (t_end - t_first_token) if t_first_token else (t_end - t_start)
    tps = output_tokens / gen_time_sec if gen_time_sec > 0 else 0

    return RequestResult(
        prompt_index=prompt_index,
        ttft_ms=ttft_ms,
        total_latency_ms=total_latency_ms,
        output_tokens=output_tokens,
        tokens_per_sec=tps,
    )


async def run_concurrency_test(
    base_url: str,
    model: str,
    concurrency: int,
    rounds: int = 1,
) -> ConcurrencyResult:
    """运行指定并发度的测试"""
    result = ConcurrencyResult(concurrency=concurrency)

    async with aiohttp.ClientSession() as session:
        for round_idx in range(rounds):
            tasks = []
            for i in range(concurrency):
                prompt_idx = (round_idx * concurrency + i) % len(TEST_PROMPTS)
                tasks.append(
                    send_streaming_request(session, base_url, model, prompt_idx)
                )

            round_results = await asyncio.gather(*tasks)
            result.results.extend(round_results)

    return result


# ────────────────────── 输出格式化 ──────────────────────

def print_header():
    print()
    print("=" * 100)
    print("  Qwen3.5-27B-FP8 推理性能基准测试")
    print("=" * 100)


def print_result_table(all_results: list[ConcurrencyResult]):
    """打印汇总结果表"""
    print()
    print("┌────────────┬────────────┬────────────┬────────────┬──────────────┬────────────────┬──────────┐")
    print("│  并发数    │ Avg TTFT   │ P50 TTFT   │ P99 TTFT   │ Avg 延迟     │  聚合吞吐      │ 成功率   │")
    print("│            │   (ms)     │   (ms)     │   (ms)     │   (ms)       │  (tokens/s)    │          │")
    print("├────────────┼────────────┼────────────┼────────────┼──────────────┼────────────────┼──────────┤")

    for r in all_results:
        print(
            f"│ {r.concurrency:^10} "
            f"│ {r.avg_ttft_ms:>8.0f}   "
            f"│ {r.p50_ttft_ms:>8.0f}   "
            f"│ {r.p99_ttft_ms:>8.0f}   "
            f"│ {r.avg_latency_ms:>10.0f}   "
            f"│ {r.aggregate_tps:>12.1f}   "
            f"│ {r.success_rate:>5.0f}%  │"
        )

    print("└────────────┴────────────┴────────────┴────────────┴──────────────┴────────────────┴──────────┘")


def print_detailed_summary(all_results: list[ConcurrencyResult]):
    """打印每个并发度的详细信息"""
    print()
    print("─" * 60)
    print("  详细数据")
    print("─" * 60)

    for r in all_results:
        print(f"\n  ▸ 并发 {r.concurrency}:")
        print(f"    请求数: {len(r.results)}  成功: {len(r.successful)}  失败: {len(r.results) - len(r.successful)}")
        print(f"    总生成 tokens: {r.total_tokens}")
        print(f"    墙钟时间: {r.wall_time_sec:.2f}s")
        print(f"    单请求平均吞吐: {r.avg_tokens_per_sec:.1f} tokens/s")
        print(f"    聚合吞吐: {r.aggregate_tps:.1f} tokens/s")

        # 打印失败信息
        failed = [x for x in r.results if not x.success]
        if failed:
            print(f"    ⚠ 失败请求:")
            for f_item in failed[:3]:
                print(f"      - {f_item.error}")


def print_scaling_analysis(all_results: list[ConcurrencyResult]):
    """打印扩展性分析"""
    if len(all_results) < 2:
        return

    baseline = all_results[0]
    if baseline.aggregate_tps == 0:
        return

    print()
    print("─" * 60)
    print("  扩展性分析 (相对于并发=1)")
    print("─" * 60)

    for r in all_results:
        tps_ratio = r.aggregate_tps / baseline.aggregate_tps if baseline.aggregate_tps > 0 else 0
        ttft_ratio = r.avg_ttft_ms / baseline.avg_ttft_ms if baseline.avg_ttft_ms > 0 else 0

        bar_len = int(tps_ratio * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)

        print(
            f"  并发 {r.concurrency:>2}  "
            f"吞吐 ×{tps_ratio:.2f}  "
            f"TTFT ×{ttft_ratio:.2f}  "
            f"|{bar}|"
        )


# ────────────────────── 预检 ──────────────────────

async def preflight_check(base_url: str, model: str) -> bool:
    """检查 vLLM 服务是否可达"""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{base_url}/models",
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    models = [m["id"] for m in data.get("data", [])]
                    print(f"  ✅ vLLM 服务可达  模型: {', '.join(models)}")
                    if model not in models:
                        print(f"  ⚠  警告: 目标模型 '{model}' 不在列表中")
                        if models:
                            print(f"     将使用: {models[0]}")
                            return models[0]
                    return model
                else:
                    print(f"  ❌ 服务响应异常: HTTP {resp.status}")
                    return None
    except Exception as e:
        print(f"  ❌ 无法连接 vLLM 服务: {e}")
        print(f"     请确认服务已在 {base_url} 启动")
        return None


# ────────────────────── 主函数 ──────────────────────

async def main():
    parser = argparse.ArgumentParser(description="Qwen3.5-27B-FP8 推理速度基准测试")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="vLLM API 地址")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="模型名称 (served-model-name)")
    parser.add_argument("--max-concurrency", type=int, default=8, help="最大并发数")
    parser.add_argument("--rounds", type=int, default=2, help="每个并发度重复轮数 (取平均)")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="每次请求最大生成 token 数")
    parser.add_argument("--warmup", action="store_true", default=True, help="先发 1 个预热请求")
    parser.add_argument("--no-warmup", action="store_false", dest="warmup")
    args = parser.parse_args()

    print_header()
    print(f"\n  配置:")
    print(f"    API:          {args.base_url}")
    print(f"    模型:          {args.model}")
    print(f"    并发范围:      1 ~ {args.max_concurrency}")
    print(f"    每并发轮数:    {args.rounds}")
    print(f"    最大生成长度:  {args.max_tokens} tokens")
    print()

    # 预检
    print("  ── 预检 ──")
    actual_model = await preflight_check(args.base_url, args.model)
    if actual_model is None:
        sys.exit(1)
    if isinstance(actual_model, str):
        args.model = actual_model

    # 预热
    if args.warmup:
        print("\n  ── 预热中 ──")
        warmup_result = await run_concurrency_test(args.base_url, args.model, 1, 1)
        if warmup_result.successful:
            print(f"  ✅ 预热完成 (TTFT={warmup_result.avg_ttft_ms:.0f}ms, "
                  f"{warmup_result.successful[0].output_tokens} tokens)")
        else:
            print(f"  ⚠ 预热请求失败: {warmup_result.results[0].error}")

    # 正式测试
    concurrency_levels = list(range(1, args.max_concurrency + 1))
    all_results: list[ConcurrencyResult] = []

    print(f"\n  ── 开始测试 ({len(concurrency_levels)} 个并发级别) ──")

    for c in concurrency_levels:
        sys.stdout.write(f"  测试并发={c} ...")
        sys.stdout.flush()

        result = await run_concurrency_test(args.base_url, args.model, c, args.rounds)
        all_results.append(result)

        if result.successful:
            print(f" 完成 (聚合 {result.aggregate_tps:.1f} tok/s, "
                  f"TTFT {result.avg_ttft_ms:.0f}ms)")
        else:
            print(f" ⚠ {len(result.results) - len(result.successful)} 个请求失败")

    # 输出结果
    print_result_table(all_results)
    print_detailed_summary(all_results)
    print_scaling_analysis(all_results)

    print()
    print("=" * 100)
    print("  测试完成!")
    print("=" * 100)
    print()


if __name__ == "__main__":
    asyncio.run(main())
