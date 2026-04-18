#!/usr/bin/env python3
"""
Concurrent pressure test for baseline vs DFlash using previously validated task suites.

Usage:
  python scripts/stress_ab_concurrent.py collect \
    --base-url http://127.0.0.1:8000/v1 \
    --model MiniMax-M2.5 \
    --service dflash \
    --concurrency 4 \
    --repeats 3 \
    --output /tmp/qwen35_stress_dflash.json

  python scripts/stress_ab_concurrent.py compare \
    --baseline /tmp/qwen35_stress_baseline.json \
    --candidate /tmp/qwen35_stress_dflash.json \
    --output /tmp/qwen35_stress_compare.json
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "MiniMax-M2.5"
DEFAULT_SEED = 20260417


@dataclass
class TaskSpec:
    id: str
    kind: str
    prompt: str
    max_tokens: int


def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


SCRIPT_DIR = Path(__file__).resolve().parent
REAL_TASKS_MOD = load_module(str(SCRIPT_DIR / "quality_ab_real_tasks.py"), "quality_ab_real_tasks_mod")
LONG_CODE_MOD = load_module(str(SCRIPT_DIR / "quality_ab_codegen_long.py"), "quality_ab_codegen_long_mod")


ALL_TASKS: list[TaskSpec] = [
    TaskSpec(
        id=task["id"],
        kind="structured",
        prompt=task["prompt"],
        max_tokens=task["max_tokens"],
    )
    for task in REAL_TASKS_MOD.STRUCTURED_TASKS
] + [
    TaskSpec(
        id=task["id"],
        kind="code",
        prompt=task["prompt"],
        max_tokens=task["max_tokens"],
    )
    for task in LONG_CODE_MOD.CODEGEN_TASKS
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect")
    collect.add_argument("--base-url", default=DEFAULT_BASE_URL)
    collect.add_argument("--model", default=DEFAULT_MODEL)
    collect.add_argument("--service", required=True)
    collect.add_argument("--concurrency", type=int, default=4)
    collect.add_argument("--repeats", type=int, default=3)
    collect.add_argument("--seed", type=int, default=DEFAULT_SEED)
    collect.add_argument("--greedy", action="store_true")
    collect.add_argument("--output", required=True)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--output", required=True)

    return parser.parse_args()


def api_post(base_url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body[:600]}") from exc


def request_completion(base_url: str, model: str, task: TaskSpec, seed: int, greedy: bool) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": task.prompt}],
        "max_tokens": task.max_tokens,
        "stream": False,
        "seed": seed,
    }
    if greedy:
        payload["temperature"] = 0.0
        payload["top_p"] = 1.0
    started = time.perf_counter()
    data = api_post(base_url, payload)
    elapsed = round(time.perf_counter() - started, 3)
    choice = data["choices"][0]
    return {
        "text": choice["message"].get("content", ""),
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage", {}),
        "latency_sec": elapsed,
    }


def validate_task(task: TaskSpec, text: str, finish_reason: str | None) -> dict:
    if task.kind == "structured":
        return REAL_TASKS_MOD.validate_structured(task.id, text, finish_reason)
    if task.kind == "code":
        return LONG_CODE_MOD.validate_task(task.id, text, finish_reason)
    raise ValueError(f"Unknown task kind: {task.kind}")


async def run_one(
    *,
    semaphore: asyncio.Semaphore,
    base_url: str,
    model: str,
    task: TaskSpec,
    run_index: int,
    seed: int,
    greedy: bool,
) -> dict:
    async with semaphore:
        result = await asyncio.to_thread(request_completion, base_url, model, task, seed, greedy)
        validation = validate_task(task, result["text"], result["finish_reason"])
        return {
            "id": task.id,
            "kind": task.kind,
            "run_index": run_index,
            "seed": seed,
            **result,
            "validation": validation,
        }


async def collect_async(args: argparse.Namespace) -> dict:
    semaphore = asyncio.Semaphore(args.concurrency)
    jobs = []
    run_order = []
    for repeat in range(args.repeats):
        for task in ALL_TASKS:
            seed = args.seed + repeat * 100 + len(run_order)
            run_order.append((task, repeat + 1, seed))
            jobs.append(
                run_one(
                    semaphore=semaphore,
                    base_url=args.base_url,
                    model=args.model,
                    task=task,
                    run_index=repeat + 1,
                    seed=seed,
                    greedy=args.greedy,
                )
            )

    results = []
    for coro in asyncio.as_completed(jobs):
        item = await coro
        results.append(item)
        print(
            json.dumps(
                {
                    "service": args.service,
                    "task": item["id"],
                    "kind": item["kind"],
                    "run_index": item["run_index"],
                    "passed": item["validation"]["passed"],
                    "finish_reason": item["finish_reason"],
                    "latency_sec": item["latency_sec"],
                },
                ensure_ascii=True,
            ),
            flush=True,
        )

    return {
        "service": args.service,
        "base_url": args.base_url,
        "model": args.model,
        "seed": args.seed,
        "concurrency": args.concurrency,
        "repeats": args.repeats,
        "greedy": args.greedy,
        "results": results,
    }


def collect(args: argparse.Namespace) -> None:
    data = asyncio.run(collect_async(args))
    Path(args.output).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {args.output}")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def summarize_runs(results: list[dict]) -> dict:
    overall_passed = sum(1 for item in results if item["validation"]["passed"])
    by_task = {}
    for item in results:
        bucket = by_task.setdefault(
            item["id"],
            {"kind": item["kind"], "passed": 0, "total": 0, "length_finishes": 0, "latencies": []},
        )
        bucket["total"] += 1
        if item["validation"]["passed"]:
            bucket["passed"] += 1
        if item["finish_reason"] == "length":
            bucket["length_finishes"] += 1
        bucket["latencies"].append(item["latency_sec"])

    for bucket in by_task.values():
        latencies = bucket.pop("latencies")
        bucket["avg_latency_sec"] = round(sum(latencies) / len(latencies), 3) if latencies else 0.0

    return {
        "overall_passed": overall_passed,
        "overall_total": len(results),
        "by_task": by_task,
    }


def exact_match_count(left_results: list[dict], right_results: list[dict]) -> int:
    right_map = {(item["id"], item["run_index"]): item for item in right_results}
    total = 0
    for item in left_results:
        peer = right_map[(item["id"], item["run_index"])]
        if normalize_text(item["text"]) == normalize_text(peer["text"]):
            total += 1
    return total


def compare(args: argparse.Namespace) -> None:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))

    baseline_summary = summarize_runs(baseline["results"])
    candidate_summary = summarize_runs(candidate["results"])

    result = {
        "baseline_service": baseline["service"],
        "candidate_service": candidate["service"],
        "baseline_summary": baseline_summary,
        "candidate_summary": candidate_summary,
        "cross_service_exact_matches": exact_match_count(baseline["results"], candidate["results"]),
    }

    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True))
    print(f"saved {args.output}")


def main() -> int:
    args = parse_args()
    if args.command == "collect":
        collect(args)
        return 0
    if args.command == "compare":
        compare(args)
        return 0
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
