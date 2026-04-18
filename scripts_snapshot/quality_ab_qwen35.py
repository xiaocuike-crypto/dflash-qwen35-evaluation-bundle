#!/usr/bin/env python3
"""
Quality A/B test for Qwen3.5 baseline vs DFlash on real-task prompts.

Usage:
  python scripts/quality_ab_qwen35.py collect \
    --base-url http://127.0.0.1:8000/v1 \
    --model MiniMax-M2.5 \
    --service baseline \
    --output /tmp/qwen35_baseline_quality.json

  python scripts/quality_ab_qwen35.py judge \
    --base-url http://127.0.0.1:8000/v1 \
    --model MiniMax-M2.5 \
    --baseline /tmp/qwen35_baseline_quality.json \
    --candidate /tmp/qwen35_dflash_quality.json \
    --output /tmp/qwen35_quality_judged.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "MiniMax-M2.5"
DEFAULT_MAX_TOKENS = 420
DEFAULT_SEED = 20260417


REAL_TASK_CASES = [
    {
        "id": "qa_doc_audit",
        "prompt": (
            "You are a senior delivery QA reviewer. A project team has prepared a "
            "market-research and competitive-analysis delivery package with these "
            "artifacts: docs/PRD.md, docs/ARCHITECTURE.md, docs/RESEARCH_PLAN.md, "
            "docs/SOURCES.md, README.md, and index.html. Produce a practical review "
            "with three sections: (1) the 5 most likely weak or missing deliverables, "
            "(2) how to verify each issue, and (3) a prioritized remediation plan. "
            "Be concrete and avoid generic advice."
        ),
    },
    {
        "id": "checkout_impl",
        "prompt": (
            "You are the lead frontend engineer for a browser-only e-commerce checkout "
            "wizard. The app must run with React via CDN plus vanilla JS modules, with "
            "no Node.js APIs. It needs three steps: cart, address plus payment, and "
            "order confirmation with invoice preview. Write an implementation plan that "
            "covers component boundaries, state management, validation rules, failure "
            "states, key data structures, and the most bug-prone areas."
        ),
    },
    {
        "id": "finance_prd",
        "prompt": (
            "You are a product manager writing an MVP PRD for a personal finance "
            "management system. The MVP should cover expense and income tracking, "
            "budget categories, monthly reports, account overview, reminders, and "
            "basic export. Produce a concise but complete PRD with target users, core "
            "scenarios, MVP scope, non-functional requirements, risks, and milestones."
        ),
    },
    {
        "id": "finance_architecture",
        "prompt": (
            "You are a software architect designing a browser-based personal finance "
            "management web app from an existing PRD. Provide a practical architecture "
            "proposal covering module boundaries, data flow, client-side storage "
            "strategy, charting and form constraints, error handling, and extension "
            "points for future features. Keep it implementation-oriented."
        ),
    },
]

CONCISE_SUFFIX = (
    " Keep the entire answer under 220 words, but still cover every requested "
    "section. Be dense, concrete, and finish cleanly."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect")
    collect.add_argument("--base-url", default=DEFAULT_BASE_URL)
    collect.add_argument("--model", default=DEFAULT_MODEL)
    collect.add_argument("--service", required=True)
    collect.add_argument("--output", required=True)
    collect.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    collect.add_argument("--seed", type=int, default=DEFAULT_SEED)
    collect.add_argument("--concise", action="store_true")

    judge = subparsers.add_parser("judge")
    judge.add_argument("--base-url", default=DEFAULT_BASE_URL)
    judge.add_argument("--model", default=DEFAULT_MODEL)
    judge.add_argument("--baseline", required=True)
    judge.add_argument("--candidate", required=True)
    judge.add_argument("--output", required=True)
    judge.add_argument("--seed", type=int, default=DEFAULT_SEED)

    return parser.parse_args()


def api_post(base_url: str, payload: dict, timeout: int = 600) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:600]}") from exc


def request_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int,
    greedy: bool,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "seed": seed,
    }
    if greedy:
        payload["temperature"] = 0.0
        payload["top_p"] = 1.0

    started = time.perf_counter()
    data = api_post(base_url, payload)
    ended = time.perf_counter()

    choice = data["choices"][0]["message"]
    usage = data.get("usage", {})
    return {
        "text": choice.get("content", ""),
        "usage": usage,
        "latency_sec": round(ended - started, 3),
        "finish_reason": data["choices"][0].get("finish_reason"),
    }


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def similarity(a: str, b: str) -> float:
    return round(difflib.SequenceMatcher(a=normalize_text(a), b=normalize_text(b)).ratio(), 4)


def extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"Judge response does not contain JSON: {text[:400]}")
    return json.loads(match.group(0))


def judge_pair(
    base_url: str,
    model: str,
    case_id: str,
    prompt: str,
    answer_a: str,
    answer_b: str,
    seed: int,
) -> dict:
    judge_prompt = f"""
You are evaluating two answers to the same user request.

Task:
{prompt}

Evaluation rules:
- Focus on instruction following, correctness, completeness, usefulness, and clarity.
- Ignore stylistic preference unless it changes usefulness.
- If both answers are comparable, choose tie.
- Be strict about unsupported claims, missing key sections, and shallow generic advice.
- Return JSON only.

Answer A:
{answer_a}

Answer B:
{answer_b}

Return exactly this JSON schema:
{{
  "winner": "A" | "B" | "tie",
  "reason": "short reason",
  "scores": {{
    "A": {{
      "instruction_following": 1-10,
      "correctness": 1-10,
      "completeness": 1-10,
      "usefulness": 1-10,
      "clarity": 1-10
    }},
    "B": {{
      "instruction_following": 1-10,
      "correctness": 1-10,
      "completeness": 1-10,
      "usefulness": 1-10,
      "clarity": 1-10
    }}
  }}
}}
""".strip()

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": judge_prompt}],
        "max_tokens": 300,
        "stream": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
    }
    data = api_post(base_url, payload)
    text = data["choices"][0]["message"].get("content", "")
    parsed = extract_json(text)
    parsed["case_id"] = case_id
    parsed["raw_text"] = text
    return parsed


def remap_winner(winner: str) -> str:
    if winner == "A":
        return "B"
    if winner == "B":
        return "A"
    return "tie"


def mean_score(score_dicts: list[dict]) -> dict:
    if not score_dicts:
        return {}
    keys = score_dicts[0].keys()
    return {
        key: round(sum(item[key] for item in score_dicts) / len(score_dicts), 2)
        for key in keys
    }


def summarize_final_winner(primary: str, swapped: str) -> str:
    if primary == swapped:
        return primary
    if "tie" in {primary, swapped}:
        return "tie"
    return "tie"


def collect(args: argparse.Namespace) -> None:
    results = {
        "service": args.service,
        "base_url": args.base_url,
        "model": args.model,
        "seed": args.seed,
        "concise": args.concise,
        "cases": [],
    }

    for case in REAL_TASK_CASES:
        prompt = case["prompt"] + CONCISE_SUFFIX if args.concise else case["prompt"]
        greedy = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=prompt,
            max_tokens=args.max_tokens,
            seed=args.seed,
            greedy=True,
        )
        sampled = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=prompt,
            max_tokens=args.max_tokens,
            seed=args.seed,
            greedy=False,
        )
        results["cases"].append(
            {
                "id": case["id"],
                "prompt": prompt,
                "greedy": greedy,
                "sampled_default_seeded": sampled,
            }
        )
        print(
            json.dumps(
                {
                    "service": args.service,
                    "case": case["id"],
                    "greedy_tokens": greedy["usage"].get("completion_tokens"),
                    "sampled_tokens": sampled["usage"].get("completion_tokens"),
                    "greedy_latency_sec": greedy["latency_sec"],
                    "sampled_latency_sec": sampled["latency_sec"],
                },
                ensure_ascii=True,
            ),
            flush=True,
        )

    output_path = Path(args.output)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {output_path}")


def judge(args: argparse.Namespace) -> None:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))

    baseline_cases = {case["id"]: case for case in baseline["cases"]}
    candidate_cases = {case["id"]: case for case in candidate["cases"]}

    case_ids = [case["id"] for case in baseline["cases"]]
    comparisons = []
    totals = {"baseline_wins": 0, "candidate_wins": 0, "ties": 0}

    for case_id in case_ids:
        left = baseline_cases[case_id]
        right = candidate_cases[case_id]

        greedy_left = left["greedy"]["text"]
        greedy_right = right["greedy"]["text"]
        sampled_left = left["sampled_default_seeded"]["text"]
        sampled_right = right["sampled_default_seeded"]["text"]

        primary = judge_pair(
            base_url=args.base_url,
            model=args.model,
            case_id=case_id,
            prompt=left["prompt"],
            answer_a=sampled_left,
            answer_b=sampled_right,
            seed=args.seed,
        )
        swapped = judge_pair(
            base_url=args.base_url,
            model=args.model,
            case_id=case_id,
            prompt=left["prompt"],
            answer_a=sampled_right,
            answer_b=sampled_left,
            seed=args.seed + 1,
        )

        primary_winner = primary["winner"]
        swapped_winner = remap_winner(swapped["winner"])
        final_winner = summarize_final_winner(primary_winner, swapped_winner)

        baseline_scores = mean_score(
            [primary["scores"]["A"], swapped["scores"]["B"]]
        )
        candidate_scores = mean_score(
            [primary["scores"]["B"], swapped["scores"]["A"]]
        )

        if final_winner == "A":
            totals["baseline_wins"] += 1
        elif final_winner == "B":
            totals["candidate_wins"] += 1
        else:
            totals["ties"] += 1

        comparison = {
            "id": case_id,
            "greedy_exact_match": normalize_text(greedy_left) == normalize_text(greedy_right),
            "greedy_similarity": similarity(greedy_left, greedy_right),
            "sampled_similarity": similarity(sampled_left, sampled_right),
            "primary_judge_winner": primary_winner,
            "swapped_judge_winner_remapped": swapped_winner,
            "final_winner": final_winner,
            "primary_reason": primary["reason"],
            "swapped_reason": swapped["reason"],
            "baseline_scores": baseline_scores,
            "candidate_scores": candidate_scores,
            "baseline_sampled_tokens": left["sampled_default_seeded"]["usage"].get("completion_tokens"),
            "candidate_sampled_tokens": right["sampled_default_seeded"]["usage"].get("completion_tokens"),
        }
        comparisons.append(comparison)
        print(json.dumps(comparison, ensure_ascii=True), flush=True)

    judged = {
        "baseline_service": baseline["service"],
        "candidate_service": candidate["service"],
        "totals": totals,
        "comparisons": comparisons,
    }
    Path(args.output).write_text(json.dumps(judged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {args.output}")


def main() -> int:
    args = parse_args()
    if args.command == "collect":
        collect(args)
        return 0
    if args.command == "judge":
        judge(args)
        return 0
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
