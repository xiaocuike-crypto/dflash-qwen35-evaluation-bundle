#!/usr/bin/env python3
"""
Execution-based A/B for longer code-generation tasks.

Usage:
  python scripts/quality_ab_codegen_long.py collect \
    --base-url http://127.0.0.1:8000/v1 \
    --model MiniMax-M2.5 \
    --service dflash \
    --output /tmp/qwen35_codegen_long_dflash.json

  python scripts/quality_ab_codegen_long.py compare \
    --baseline /tmp/qwen35_codegen_long_baseline.json \
    --candidate /tmp/qwen35_codegen_long_dflash.json \
    --output /tmp/qwen35_codegen_long_compare.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "MiniMax-M2.5"
DEFAULT_SEED = 20260417


CODEGEN_TASKS = [
    {
        "id": "checkout_pricing_module",
        "max_tokens": 1100,
        "prompt": """
Implement Python code only, no markdown fences, no explanation.
Use only the standard library. No comments, no docstrings, no example usage.

Write a module that defines exactly these callables:
- normalize_email(email: str) -> str | None
- validate_line_items(items: list[dict]) -> list[str]
- compute_checkout_totals(items: list[dict], coupon: str | None = None) -> dict

Rules:
- normalize_email:
  - trim spaces and lowercase
  - valid only if it contains exactly one @ and at least one dot after the @
  - otherwise return None
- validate_line_items:
  - each item is a dict with sku, qty, price, taxable optional
  - sku must be non-empty string
  - qty must be int >= 1
  - price must be int or float >= 0
  - return sorted unique error codes from:
    empty_items, missing_sku, invalid_qty, invalid_price
  - return [] if valid
- compute_checkout_totals:
  - first call validate_line_items and raise ValueError if there are any errors
  - subtotal is sum(qty * price)
  - taxable defaults to True when missing
  - taxable_subtotal is sum of taxable line subtotals
  - coupons:
    - SAVE10 => 10 percent off subtotal
    - VIP20 => 20 percent off subtotal only if subtotal >= 100
    - FREESHIP => shipping is 0
    - all other coupons are ignored
  - shipping is 0 if subtotal >= 80 or coupon == FREESHIP, else 9.99
  - tax is 8.5 percent of taxable_subtotal
  - total is subtotal - discount + tax + shipping
  - round monetary fields to 2 decimals
  - return dict with keys:
    subtotal, taxable_subtotal, discount, tax, shipping, total, applied_coupon
""".strip(),
    },
    {
        "id": "finance_ledger_module",
        "max_tokens": 1300,
        "prompt": """
Implement Python code only, no markdown fences, no explanation.
Use only the standard library. No comments, no docstrings, no example usage.

Write a module that defines exactly one public class:
- FinanceLedger

Behavior:
- FinanceLedger(budgets: dict[str, float] | None = None)
- add_transaction(tx: dict) -> bool
- month_summary(month: str) -> dict
- daily_balance_series(month: str) -> list[dict]
- export_rows() -> list[dict]

Rules:
- valid transactions need:
  - amount: int or float > 0
  - type: income or expense
  - category: non-empty string
  - date: ISO format YYYY-MM-DD
- invalid transactions are ignored and add_transaction returns False
- valid transactions are stored as normalized copies:
  - amount rounded to 2 decimals
  - type lowercased
  - category stripped
  - date preserved as YYYY-MM-DD
- month_summary(month):
  - month format YYYY-MM
  - returns dict with:
    income_total, expense_total, net_total,
    category_expense, overspent_categories, transaction_count
  - category_expense maps expense category to total amount in that month
  - overspent_categories is a list of:
    {"category": str, "overspend": float}
  - overspent_categories only includes categories whose expense total exceeds the matching budget
  - sort overspent_categories by overspend desc then category asc
- daily_balance_series(month):
  - returns list of {"date": "YYYY-MM-DD", "net": float}
  - include only dates that have at least one valid transaction in that month
  - net is cumulative income minus expense through that date
  - sort by date ascending
- export_rows():
  - return all stored rows sorted by date asc, category asc, type asc, amount asc
""".strip(),
    },
    {
        "id": "research_evidence_module",
        "max_tokens": 1300,
        "prompt": """
Implement Python code only, no markdown fences, no explanation.
Use only the standard library. No comments, no docstrings, no example usage.

Write a module that defines exactly these callables:
- normalize_source_record(record: dict) -> dict | None
- score_source(record: dict) -> int
- build_evidence_board(records: list[dict]) -> dict

Rules:
- valid source records need:
  - title: non-empty string
  - url: non-empty string
  - kind: paid, owned, earned, or internal
  - freshness_days: int >= 0
  - credibility: int from 1 to 5
  - tags: list of non-empty strings
- normalize_source_record:
  - trim title
  - lowercase and trim url
  - lowercase kind
  - normalize tags to lowercase trimmed unique sorted list
  - return None if invalid
- score_source:
  - accept a normalized valid record
  - score = credibility * 20
    + max(0, 30 - freshness_days // 7)
    + kind bonus where internal=8, owned=5, earned=3, paid=1
- build_evidence_board:
  - normalize all valid records and discard invalid ones
  - dedupe by normalized url
  - if duplicates share a url, keep the record with:
    1) higher score
    2) lower freshness_days
    3) title asc
  - return dict with keys:
    total_sources,
    top_sources,
    tag_counts,
    weak_tags,
    kinds_breakdown
  - top_sources is top 3 kept records as list of dicts:
    {"title": str, "url": str, "score": int}
    sorted by score desc, freshness_days asc, title asc
  - tag_counts maps tag to count across kept records
  - weak_tags are tags with count == 1 sorted asc
  - kinds_breakdown maps kind to kept record count
""".strip(),
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect")
    collect.add_argument("--base-url", default=DEFAULT_BASE_URL)
    collect.add_argument("--model", default=DEFAULT_MODEL)
    collect.add_argument("--service", required=True)
    collect.add_argument("--output", required=True)
    collect.add_argument("--seed", type=int, default=DEFAULT_SEED)

    repeat = subparsers.add_parser("repeat-default")
    repeat.add_argument("--base-url", default=DEFAULT_BASE_URL)
    repeat.add_argument("--model", default=DEFAULT_MODEL)
    repeat.add_argument("--service", required=True)
    repeat.add_argument("--task-id")
    repeat.add_argument("--repeats", type=int, default=3)
    repeat.add_argument("--output", required=True)
    repeat.add_argument("--seed", type=int, default=DEFAULT_SEED)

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


def request_completion(
    *,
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
    elapsed = round(time.perf_counter() - started, 3)
    choice = data["choices"][0]
    return {
        "text": choice["message"].get("content", ""),
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage", {}),
        "latency_sec": elapsed,
    }


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_python_code(text: str) -> str:
    stripped = text.strip()
    fenced = re.search(r"```(?:python)?\s*(.*?)```", stripped, re.S)
    if fenced:
        return fenced.group(1).strip()
    return stripped


def load_namespace(code: str) -> dict:
    namespace: dict = {}
    compiled = compile(code, "<generated>", "exec")
    exec(compiled, namespace, namespace)
    return namespace


def assert_equal(actual, expected, label: str) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def assert_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def validate_checkout_pricing(code: str) -> list[str]:
    ns = load_namespace(code)
    normalize_email = ns.get("normalize_email")
    validate_line_items = ns.get("validate_line_items")
    compute_checkout_totals = ns.get("compute_checkout_totals")
    if not all(callable(fn) for fn in [normalize_email, validate_line_items, compute_checkout_totals]):
        return ["missing_required_callables"]

    assert_equal(normalize_email(" Ada@Example.COM "), "ada@example.com", "normalize_email_valid")
    assert_equal(normalize_email("bad-email"), None, "normalize_email_invalid")

    invalid_items = [{"sku": "", "qty": 0, "price": -1}]
    assert_equal(
        validate_line_items(invalid_items),
        ["invalid_price", "invalid_qty", "missing_sku"],
        "validate_line_items_invalid",
    )
    assert_equal(validate_line_items([]), ["empty_items"], "validate_line_items_empty")

    items = [
        {"sku": "sku_a", "qty": 2, "price": 10.0},
        {"sku": "sku_b", "qty": 1, "price": 20.0, "taxable": False},
    ]
    no_coupon = compute_checkout_totals(items)
    assert_equal(
        no_coupon,
        {
            "subtotal": 40.0,
            "taxable_subtotal": 20.0,
            "discount": 0.0,
            "tax": 1.7,
            "shipping": 9.99,
            "total": 51.69,
            "applied_coupon": None,
        },
        "compute_totals_no_coupon",
    )

    vip_items = [{"sku": "sku_c", "qty": 2, "price": 60.0}]
    vip = compute_checkout_totals(vip_items, "VIP20")
    assert_equal(vip["applied_coupon"], "VIP20", "vip_applied")
    assert_close(vip["discount"], 24.0, "vip_discount")
    assert_close(vip["tax"], 10.2, "vip_tax")
    assert_close(vip["shipping"], 0.0, "vip_shipping")
    assert_close(vip["total"], 106.2, "vip_total")

    free = compute_checkout_totals(items, "FREESHIP")
    assert_equal(free["applied_coupon"], "FREESHIP", "free_applied")
    assert_close(free["shipping"], 0.0, "free_shipping")

    try:
        compute_checkout_totals(invalid_items)
    except ValueError:
        pass
    else:
        raise AssertionError("compute_totals_invalid_should_raise")

    return []


def validate_finance_ledger(code: str) -> list[str]:
    ns = load_namespace(code)
    FinanceLedger = ns.get("FinanceLedger")
    if not isinstance(FinanceLedger, type):
        return ["missing_finance_ledger_class"]

    ledger = FinanceLedger({"food": 100.0, "transport": 80.0, "tools": 50.0})
    assert_equal(
        ledger.add_transaction({"amount": 1000, "type": "income", "category": "salary", "date": "2026-04-01"}),
        True,
        "add_income",
    )
    assert_equal(
        ledger.add_transaction({"amount": 40, "type": "expense", "category": "food", "date": "2026-04-02"}),
        True,
        "add_food_1",
    )
    assert_equal(
        ledger.add_transaction({"amount": 70, "type": "expense", "category": "food", "date": "2026-04-02"}),
        True,
        "add_food_2",
    )
    assert_equal(
        ledger.add_transaction({"amount": 90, "type": "expense", "category": "transport", "date": "2026-04-03"}),
        True,
        "add_transport",
    )
    assert_equal(
        ledger.add_transaction({"amount": 25.456, "type": "expense", "category": "tools", "date": "2026-04-05"}),
        True,
        "add_tools",
    )
    assert_equal(
        ledger.add_transaction({"amount": -1, "type": "expense", "category": "bad", "date": "2026-04-06"}),
        False,
        "reject_invalid",
    )

    summary = ledger.month_summary("2026-04")
    assert_equal(summary["transaction_count"], 5, "summary_count")
    assert_close(summary["income_total"], 1000.0, "summary_income")
    assert_close(summary["expense_total"], 225.46, "summary_expense")
    assert_close(summary["net_total"], 774.54, "summary_net")
    assert_equal(
        summary["category_expense"],
        {"food": 110.0, "tools": 25.46, "transport": 90.0},
        "summary_category_expense",
    )
    assert_equal(
        summary["overspent_categories"],
        [
            {"category": "food", "overspend": 10.0},
            {"category": "transport", "overspend": 10.0},
        ],
        "summary_overspent",
    )

    series = ledger.daily_balance_series("2026-04")
    assert_equal(
        series,
        [
            {"date": "2026-04-01", "net": 1000.0},
            {"date": "2026-04-02", "net": 890.0},
            {"date": "2026-04-03", "net": 800.0},
            {"date": "2026-04-05", "net": 774.54},
        ],
        "daily_balance_series",
    )

    exported = ledger.export_rows()
    assert_equal(exported[0]["category"], "salary", "export_first")
    assert_equal(exported[-1]["category"], "tools", "export_last")
    assert_close(exported[-1]["amount"], 25.46, "export_amount_rounding")

    return []


def validate_research_evidence(code: str) -> list[str]:
    ns = load_namespace(code)
    normalize_source_record = ns.get("normalize_source_record")
    score_source = ns.get("score_source")
    build_evidence_board = ns.get("build_evidence_board")
    if not all(callable(fn) for fn in [normalize_source_record, score_source, build_evidence_board]):
        return ["missing_required_callables"]

    normalized = normalize_source_record(
        {
            "title": "  Gartner Report ",
            "url": " HTTPS://EXAMPLE.COM/A ",
            "kind": "Owned",
            "freshness_days": 5,
            "credibility": 4,
            "tags": [" AI ", "Market", "ai"],
        }
    )
    assert_equal(
        normalized,
        {
            "title": "Gartner Report",
            "url": "https://example.com/a",
            "kind": "owned",
            "freshness_days": 5,
            "credibility": 4,
            "tags": ["ai", "market"],
        },
        "normalize_source_record",
    )
    assert_equal(normalize_source_record({"title": "", "url": "x", "kind": "paid", "freshness_days": 1, "credibility": 3, "tags": ["a"]}), None, "normalize_invalid")
    assert_equal(score_source(normalized), 115, "score_source")

    board = build_evidence_board(
        [
            {
                "title": "Report A",
                "url": "https://example.com/a",
                "kind": "owned",
                "freshness_days": 5,
                "credibility": 4,
                "tags": ["ai", "market"],
            },
            {
                "title": "Report A Older",
                "url": "https://example.com/a",
                "kind": "owned",
                "freshness_days": 15,
                "credibility": 4,
                "tags": ["ai"],
            },
            {
                "title": "Internal Notes",
                "url": "https://example.com/internal",
                "kind": "internal",
                "freshness_days": 1,
                "credibility": 5,
                "tags": ["planning", "market"],
            },
            {
                "title": "Press Roundup",
                "url": "https://example.com/pr",
                "kind": "earned",
                "freshness_days": 30,
                "credibility": 3,
                "tags": ["news"],
            },
            {
                "title": "Bad",
                "url": "",
                "kind": "earned",
                "freshness_days": 30,
                "credibility": 3,
                "tags": ["news"],
            },
        ]
    )
    assert_equal(board["total_sources"], 3, "board_total_sources")
    assert_equal(
        board["top_sources"],
        [
            {"title": "Internal Notes", "url": "https://example.com/internal", "score": 138},
            {"title": "Report A", "url": "https://example.com/a", "score": 115},
            {"title": "Press Roundup", "url": "https://example.com/pr", "score": 89},
        ],
        "board_top_sources",
    )
    assert_equal(board["tag_counts"], {"ai": 1, "market": 2, "news": 1, "planning": 1}, "board_tag_counts")
    assert_equal(board["weak_tags"], ["ai", "news", "planning"], "board_weak_tags")
    assert_equal(board["kinds_breakdown"], {"earned": 1, "internal": 1, "owned": 1}, "board_kinds_breakdown")

    return []


def validate_task(task_id: str, text: str, finish_reason: str | None) -> dict:
    if finish_reason == "length":
        return {"passed": False, "errors": ["finish_reason_length"]}

    code = extract_python_code(text)
    try:
        if task_id == "checkout_pricing_module":
            errors = validate_checkout_pricing(code)
        elif task_id == "finance_ledger_module":
            errors = validate_finance_ledger(code)
        elif task_id == "research_evidence_module":
            errors = validate_research_evidence(code)
        else:
            raise ValueError(f"Unknown task: {task_id}")
        return {"passed": not errors, "errors": errors}
    except Exception as exc:
        return {"passed": False, "errors": [f"exception:{type(exc).__name__}:{exc}"]}


def collect(args: argparse.Namespace) -> None:
    output = {
        "service": args.service,
        "base_url": args.base_url,
        "model": args.model,
        "seed": args.seed,
        "tasks": [],
    }

    for task in CODEGEN_TASKS:
        default_run = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=task["prompt"],
            max_tokens=task["max_tokens"],
            seed=args.seed,
            greedy=False,
        )
        greedy_1 = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=task["prompt"],
            max_tokens=task["max_tokens"],
            seed=args.seed,
            greedy=True,
        )
        greedy_2 = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=task["prompt"],
            max_tokens=task["max_tokens"],
            seed=args.seed,
            greedy=True,
        )
        item = {
            "id": task["id"],
            "default": {**default_run, "validation": validate_task(task["id"], default_run["text"], default_run["finish_reason"])},
            "greedy_1": {**greedy_1, "validation": validate_task(task["id"], greedy_1["text"], greedy_1["finish_reason"])},
            "greedy_2": {**greedy_2, "validation": validate_task(task["id"], greedy_2["text"], greedy_2["finish_reason"])},
        }
        output["tasks"].append(item)
        print(
            json.dumps(
                {
                    "service": args.service,
                    "task": task["id"],
                    "default_passed": item["default"]["validation"]["passed"],
                    "greedy_1_passed": item["greedy_1"]["validation"]["passed"],
                    "greedy_2_passed": item["greedy_2"]["validation"]["passed"],
                },
                ensure_ascii=True,
            ),
            flush=True,
        )

    Path(args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {args.output}")


def repeat_default(args: argparse.Namespace) -> None:
    tasks = CODEGEN_TASKS
    if args.task_id:
        tasks = [task for task in CODEGEN_TASKS if task["id"] == args.task_id]
        if not tasks:
            raise ValueError(f"Unknown task id: {args.task_id}")

    output = {
        "service": args.service,
        "base_url": args.base_url,
        "model": args.model,
        "seed": args.seed,
        "repeats": args.repeats,
        "tasks": [],
    }

    for task in tasks:
        runs = []
        for idx in range(args.repeats):
            run = request_completion(
                base_url=args.base_url,
                model=args.model,
                prompt=task["prompt"],
                max_tokens=task["max_tokens"],
                seed=args.seed + idx,
                greedy=False,
            )
            validation = validate_task(task["id"], run["text"], run["finish_reason"])
            runs.append({**run, "validation": validation})
            print(
                json.dumps(
                    {
                        "service": args.service,
                        "task": task["id"],
                        "repeat": idx + 1,
                        "passed": validation["passed"],
                        "finish_reason": run["finish_reason"],
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )
        output["tasks"].append({"id": task["id"], "runs": runs})

    Path(args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {args.output}")


def count_passed(items: list[dict], modes: list[str]) -> dict[str, int]:
    counts = {mode: 0 for mode in modes}
    for item in items:
        for mode in modes:
            if item[mode]["validation"]["passed"]:
                counts[mode] += 1
    return counts


def count_self_exact(items: list[dict], left: str, right: str) -> int:
    total = 0
    for item in items:
        if normalize_text(item[left]["text"]) == normalize_text(item[right]["text"]):
            total += 1
    return total


def count_cross_exact(left_items: list[dict], right_items: list[dict], mode: str) -> int:
    total = 0
    right_map = {item["id"]: item for item in right_items}
    for item in left_items:
        if normalize_text(item[mode]["text"]) == normalize_text(right_map[item["id"]][mode]["text"]):
            total += 1
    return total


def compare(args: argparse.Namespace) -> None:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    modes = ["default", "greedy_1", "greedy_2"]

    result = {
        "baseline_service": baseline["service"],
        "candidate_service": candidate["service"],
        "summary": {
            "baseline_passes": count_passed(baseline["tasks"], modes),
            "candidate_passes": count_passed(candidate["tasks"], modes),
            "baseline_self_exact": count_self_exact(baseline["tasks"], "greedy_1", "greedy_2"),
            "candidate_self_exact": count_self_exact(candidate["tasks"], "greedy_1", "greedy_2"),
            "cross_service_greedy_exact": count_cross_exact(baseline["tasks"], candidate["tasks"], "greedy_1"),
        },
        "diffs": [],
    }

    candidate_map = {item["id"]: item for item in candidate["tasks"]}
    for item in baseline["tasks"]:
        peer = candidate_map[item["id"]]
        diff = {"id": item["id"]}
        for mode in modes:
            diff[mode] = {
                "baseline_passed": item[mode]["validation"]["passed"],
                "candidate_passed": peer[mode]["validation"]["passed"],
                "baseline_finish_reason": item[mode]["finish_reason"],
                "candidate_finish_reason": peer[mode]["finish_reason"],
            }
        result["diffs"].append(diff)

    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=True))
    print(f"saved {args.output}")


def main() -> int:
    args = parse_args()
    if args.command == "collect":
        collect(args)
        return 0
    if args.command == "repeat-default":
        repeat_default(args)
        return 0
    if args.command == "compare":
        compare(args)
        return 0
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
