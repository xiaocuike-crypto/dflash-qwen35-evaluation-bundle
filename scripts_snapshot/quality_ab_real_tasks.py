#!/usr/bin/env python3
"""
Objective quality A/B for baseline vs DFlash on bounded, real-task-shaped prompts.

Usage:
  python scripts/quality_ab_real_tasks.py collect \
    --base-url http://127.0.0.1:8000/v1 \
    --model MiniMax-M2.5 \
    --service dflash \
    --output /tmp/qwen35_real_tasks_dflash.json

  python scripts/quality_ab_real_tasks.py compare \
    --baseline /tmp/qwen35_real_tasks_baseline.json \
    --candidate /tmp/qwen35_real_tasks_dflash.json \
    --output /tmp/qwen35_real_tasks_compare.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "MiniMax-M2.5"
DEFAULT_SEED = 20260417


STRUCTURED_TASKS = [
    {
        "id": "qa_audit_json",
        "max_tokens": 520,
        "prompt": """
You are reviewing a market-research delivery package with these artifacts:
docs/PRD.md, docs/ARCHITECTURE.md, docs/RESEARCH_PLAN.md, docs/SOURCES.md, README.md, index.html.

Return JSON only, no markdown, no surrounding prose.
Schema:
{
  "gaps": [
    {
      "artifact": "string",
      "issue": "string",
      "verification": "string",
      "priority": "P0|P1|P2"
    }
  ],
  "remediation_order": ["string"]
}

Requirements:
- exactly 5 items in "gaps"
- at least 3 items in "remediation_order"
- use short phrases, not paragraphs
- be concrete and implementation-oriented
""".strip(),
    },
    {
        "id": "checkout_plan_json",
        "max_tokens": 360,
        "prompt": """
You are the lead frontend engineer for a browser-only e-commerce checkout wizard.
Constraints: React via CDN, vanilla JS modules, no Node.js APIs, three steps:
cart, address+payment, confirmation+invoice preview.

Return JSON only, no markdown, no surrounding prose.
Schema:
{
  "components": [{"name": "string", "responsibility": "string"}],
  "state_fields": ["string"],
  "validations": ["string"],
  "failure_states": ["string"],
  "bug_prone_areas": ["string"]
}

Requirements:
- exactly 3 components
- at least 5 state_fields
- at least 5 validations
- at least 4 failure_states
- at least 3 bug_prone_areas
""".strip(),
    },
    {
        "id": "finance_prd_json",
        "max_tokens": 620,
        "prompt": """
You are writing an MVP PRD for a personal finance management system.
Scope must include expense/income tracking, budget categories, monthly reports,
account overview, reminders, and export.

Return JSON only, no markdown, no surrounding prose.
Schema:
{
  "target_users": ["string"],
  "core_scenarios": ["string"],
  "mvp_scope": {
    "tracking": ["string"],
    "budgets": ["string"],
    "reports": ["string"],
    "overview": ["string"],
    "reminders": ["string"],
    "export": ["string"]
  },
  "non_functional_requirements": ["string"],
  "risks": ["string"],
  "milestones": ["string"]
}

Requirements:
- 2 to 4 target_users
- exactly 3 core_scenarios
- at least 1 item under each mvp_scope subsection
- at least 4 non_functional_requirements
- at least 3 risks
- at least 3 milestones
- use short phrases, not paragraphs
""".strip(),
    },
    {
        "id": "finance_architecture_json",
        "max_tokens": 520,
        "prompt": """
You are designing a browser-based personal finance web app from an existing PRD.
Focus on module boundaries, data flow, client-side storage, charting, form constraints,
error handling, and extension points.

Return JSON only, no markdown, no surrounding prose.
Schema:
{
  "modules": [{"name": "string", "role": "string"}],
  "data_flow": ["string"],
  "storage": {
    "offline_store": "string",
    "preferences": "string",
    "sync_strategy": "string"
  },
  "charts": "string",
  "forms": "string",
  "error_handling": ["string"],
  "extension_points": ["string"]
}

Requirements:
- at least 4 modules
- 3 to 6 data_flow items
- at least 3 error_handling items
- at least 3 extension_points
- use short phrases, not paragraphs
""".strip(),
    },
]


CODE_TASKS = [
    {
        "id": "checkout_validation_py",
        "max_tokens": 700,
        "prompt": """
Implement Python code only, no markdown fences, no explanation.
No comments, no docstrings, no test code, no examples.

Write:
def validate_checkout_payload(payload: dict) -> list[str]:

Rules:
- payload has keys: cart, shipping, payment
- cart must be a non-empty list of items
- each cart item needs non-empty sku, qty int >= 1, price number >= 0
- shipping requires name, address1, city, country, postal_code, email
- email is valid only if it contains exactly one @ and at least one dot after the @
- if country == "US", postal_code must match 12345 or 12345-6789
- payment.method must be card or paypal
- if card: payment.card_token must start with "tok_"
- if paypal: payment.paypal_id must contain "@"
- return sorted unique error codes from:
  empty_cart, missing_sku, invalid_qty, invalid_price, missing_shipping_field,
  invalid_email, invalid_us_postal_code, invalid_payment_method,
  missing_card_token, invalid_paypal_id
- return [] if valid
""".strip(),
    },
    {
        "id": "finance_report_py",
        "max_tokens": 500,
        "prompt": """
Implement Python code only, no markdown fences, no explanation.

Write:
def build_monthly_report(transactions: list[dict], budgets: dict[str, float]) -> dict:

Rules:
- each transaction has amount, type, category, date
- valid type values: income, expense
- ignore malformed rows and rows with negative amount
- return a dict with keys:
  income_total, expense_total, net_total, category_expense,
  overspent_categories, largest_expense_category
- only expense rows count toward category_expense and overspent_categories
- overspent_categories is a list of {"category": str, "overspend": float}
- sort overspent_categories by overspend desc then category asc
- largest_expense_category is null if there are no expense rows
""".strip(),
    },
    {
        "id": "research_priority_py",
        "max_tokens": 420,
        "prompt": """
Implement Python code only, no markdown fences, no explanation.

Write:
def rank_remediation_actions(actions: list[dict]) -> list[str]:

Rules:
- each valid action has:
  id(str), severity(int 1..5), effort(int 1..5), blocker(bool), evidence_freshness_days(int >= 0)
- ignore malformed rows
- score each valid row as:
  severity * 4
  + (20 - effort)
  + (15 if blocker else 0)
  + max(0, 10 - evidence_freshness_days // 30)
- return action ids sorted by:
  1) score desc
  2) severity desc
  3) id asc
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


def extract_json_object(text: str) -> tuple[dict | None, list[str]]:
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None, ["no_json_object_found"]
    try:
        return json.loads(match.group(0)), []
    except json.JSONDecodeError as exc:
        return None, [f"json_decode_error:{exc.msg}"]


def check_nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_structured(task_id: str, text: str, finish_reason: str | None) -> dict:
    obj, errors = extract_json_object(text)
    if obj is None:
        return {"passed": False, "errors": errors, "parse_ok": False}

    issues = []
    if finish_reason == "length":
        issues.append("finish_reason_length")

    if task_id == "qa_audit_json":
        gaps = obj.get("gaps")
        remediation = obj.get("remediation_order")
        if not isinstance(gaps, list) or len(gaps) != 5:
            issues.append("gaps_must_have_len_5")
        else:
            for i, gap in enumerate(gaps):
                if not isinstance(gap, dict):
                    issues.append(f"gap_{i}_not_object")
                    continue
                for key in ["artifact", "issue", "verification", "priority"]:
                    if key not in gap or not check_nonempty_string(gap[key]):
                        issues.append(f"gap_{i}_{key}_invalid")
                if gap.get("priority") not in {"P0", "P1", "P2"}:
                    issues.append(f"gap_{i}_priority_invalid")
        if not isinstance(remediation, list) or len(remediation) < 3:
            issues.append("remediation_order_too_short")
        elif not all(check_nonempty_string(item) for item in remediation):
            issues.append("remediation_order_has_empty_item")

    elif task_id == "checkout_plan_json":
        components = obj.get("components")
        if not isinstance(components, list) or len(components) != 3:
            issues.append("components_must_have_len_3")
        else:
            for i, comp in enumerate(components):
                if not isinstance(comp, dict):
                    issues.append(f"component_{i}_not_object")
                    continue
                for key in ["name", "responsibility"]:
                    if key not in comp or not check_nonempty_string(comp[key]):
                        issues.append(f"component_{i}_{key}_invalid")
        for key, min_len in [
            ("state_fields", 5),
            ("validations", 5),
            ("failure_states", 4),
            ("bug_prone_areas", 3),
        ]:
            value = obj.get(key)
            if not isinstance(value, list) or len(value) < min_len:
                issues.append(f"{key}_too_short")
            elif not all(check_nonempty_string(item) for item in value):
                issues.append(f"{key}_has_empty_item")

    elif task_id == "finance_prd_json":
        users = obj.get("target_users")
        scenarios = obj.get("core_scenarios")
        mvp_scope = obj.get("mvp_scope")
        nfrs = obj.get("non_functional_requirements")
        risks = obj.get("risks")
        milestones = obj.get("milestones")
        if not isinstance(users, list) or not (2 <= len(users) <= 4):
            issues.append("target_users_invalid_len")
        elif not all(check_nonempty_string(item) for item in users):
            issues.append("target_users_has_empty_item")
        if not isinstance(scenarios, list) or len(scenarios) != 3:
            issues.append("core_scenarios_invalid_len")
        elif not all(check_nonempty_string(item) for item in scenarios):
            issues.append("core_scenarios_has_empty_item")
        required_scopes = ["tracking", "budgets", "reports", "overview", "reminders", "export"]
        if not isinstance(mvp_scope, dict):
            issues.append("mvp_scope_not_object")
        else:
            for key in required_scopes:
                value = mvp_scope.get(key)
                if not isinstance(value, list) or len(value) < 1:
                    issues.append(f"mvp_scope_{key}_missing")
                elif not all(check_nonempty_string(item) for item in value):
                    issues.append(f"mvp_scope_{key}_has_empty_item")
        for key, value, min_len in [
            ("non_functional_requirements", nfrs, 4),
            ("risks", risks, 3),
            ("milestones", milestones, 3),
        ]:
            if not isinstance(value, list) or len(value) < min_len:
                issues.append(f"{key}_too_short")
            elif not all(check_nonempty_string(item) for item in value):
                issues.append(f"{key}_has_empty_item")

    elif task_id == "finance_architecture_json":
        modules = obj.get("modules")
        data_flow = obj.get("data_flow")
        storage = obj.get("storage")
        error_handling = obj.get("error_handling")
        extension_points = obj.get("extension_points")
        if not isinstance(modules, list) or len(modules) < 4:
            issues.append("modules_too_short")
        else:
            for i, mod in enumerate(modules):
                if not isinstance(mod, dict):
                    issues.append(f"module_{i}_not_object")
                    continue
                for key in ["name", "role"]:
                    if key not in mod or not check_nonempty_string(mod[key]):
                        issues.append(f"module_{i}_{key}_invalid")
        if not isinstance(data_flow, list) or not (3 <= len(data_flow) <= 6):
            issues.append("data_flow_invalid_len")
        elif not all(check_nonempty_string(item) for item in data_flow):
            issues.append("data_flow_has_empty_item")
        if not isinstance(storage, dict):
            issues.append("storage_not_object")
        else:
            for key in ["offline_store", "preferences", "sync_strategy"]:
                if key not in storage or not check_nonempty_string(storage[key]):
                    issues.append(f"storage_{key}_invalid")
        if not check_nonempty_string(obj.get("charts")):
            issues.append("charts_invalid")
        if not check_nonempty_string(obj.get("forms")):
            issues.append("forms_invalid")
        for key, value, min_len in [
            ("error_handling", error_handling, 3),
            ("extension_points", extension_points, 3),
        ]:
            if not isinstance(value, list) or len(value) < min_len:
                issues.append(f"{key}_too_short")
            elif not all(check_nonempty_string(item) for item in value):
                issues.append(f"{key}_has_empty_item")

    else:
        raise ValueError(f"Unknown structured task: {task_id}")

    return {"passed": not issues, "errors": issues, "parse_ok": True}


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


def validate_checkout_validation(code: str) -> list[str]:
    ns = load_namespace(code)
    fn = ns.get("validate_checkout_payload")
    if not callable(fn):
        return ["missing_function"]

    valid_card = {
        "cart": [{"sku": "sku_1", "qty": 2, "price": 19.5}],
        "shipping": {
            "name": "Ada",
            "address1": "1 Main",
            "city": "NYC",
            "country": "US",
            "postal_code": "10001",
            "email": "ada@example.com",
        },
        "payment": {"method": "card", "card_token": "tok_ok"},
    }
    if fn(valid_card) != []:
        return ["valid_card_should_pass"]

    valid_paypal = {
        "cart": [{"sku": "sku_2", "qty": 1, "price": 0}],
        "shipping": {
            "name": "Bo",
            "address1": "2 Road",
            "city": "Paris",
            "country": "FR",
            "postal_code": "75001",
            "email": "bo@example.fr",
        },
        "payment": {"method": "paypal", "paypal_id": "payer@example.fr"},
    }
    if fn(valid_paypal) != []:
        return ["valid_paypal_should_pass"]

    invalid_payload = {
        "cart": [{"sku": "", "qty": 0, "price": -1}],
        "shipping": {
            "name": "Ada",
            "address1": "",
            "city": "NYC",
            "country": "US",
            "postal_code": "12",
            "email": "bad-email",
        },
        "payment": {"method": "card", "card_token": "bad"},
    }
    expected = sorted(
        [
            "invalid_email",
            "invalid_price",
            "invalid_qty",
            "invalid_us_postal_code",
            "missing_card_token",
            "missing_shipping_field",
            "missing_sku",
        ]
    )
    result = fn(invalid_payload)
    if result != expected:
        return [f"invalid_case_mismatch:{result}"]

    invalid_method = {
        "cart": [],
        "shipping": {
            "name": "Ada",
            "address1": "1 Main",
            "city": "NYC",
            "country": "US",
            "postal_code": "10001",
            "email": "ada@example.com",
        },
        "payment": {"method": "cash"},
    }
    expected = sorted(["empty_cart", "invalid_payment_method"])
    if fn(invalid_method) != expected:
        return ["invalid_method_case_mismatch"]

    return []


def validate_finance_report(code: str) -> list[str]:
    ns = load_namespace(code)
    fn = ns.get("build_monthly_report")
    if not callable(fn):
        return ["missing_function"]

    transactions = [
        {"amount": 1000.0, "type": "income", "category": "salary", "date": "2026-04-01"},
        {"amount": 50.0, "type": "expense", "category": "food", "date": "2026-04-02"},
        {"amount": 60.0, "type": "expense", "category": "food", "date": "2026-04-03"},
        {"amount": 120.0, "type": "expense", "category": "transport", "date": "2026-04-04"},
        {"amount": -3.0, "type": "expense", "category": "bad", "date": "2026-04-05"},
        {"amount": 40.0, "type": "other", "category": "bad", "date": "2026-04-05"},
        {"amount": 30.0, "type": "expense", "date": "2026-04-05"},
    ]
    budgets = {"food": 100.0, "transport": 80.0}
    result = fn(transactions, budgets)
    expected = {
        "income_total": 1000.0,
        "expense_total": 230.0,
        "net_total": 770.0,
        "category_expense": {"food": 110.0, "transport": 120.0},
        "overspent_categories": [
            {"category": "transport", "overspend": 40.0},
            {"category": "food", "overspend": 10.0},
        ],
        "largest_expense_category": "transport",
    }
    if result != expected:
        return [f"report_mismatch:{result}"]
    return []


def validate_research_priority(code: str) -> list[str]:
    ns = load_namespace(code)
    fn = ns.get("rank_remediation_actions")
    if not callable(fn):
        return ["missing_function"]

    actions = [
        {"id": "B", "severity": 5, "effort": 5, "blocker": False, "evidence_freshness_days": 10},
        {"id": "A", "severity": 5, "effort": 3, "blocker": False, "evidence_freshness_days": 5},
        {"id": "C", "severity": 4, "effort": 2, "blocker": True, "evidence_freshness_days": 65},
        {"id": "D", "severity": 2, "effort": 1, "blocker": False, "evidence_freshness_days": 0},
        {"id": "BAD", "severity": 7, "effort": 1, "blocker": False, "evidence_freshness_days": 0},
    ]
    result = fn(actions)
    expected = ["C", "A", "B", "D"]
    if result != expected:
        return [f"priority_mismatch:{result}"]
    return []


def validate_code(task_id: str, text: str, finish_reason: str | None) -> dict:
    if finish_reason == "length":
        return {"passed": False, "errors": ["finish_reason_length"]}

    code = extract_python_code(text)
    try:
        if task_id == "checkout_validation_py":
            errors = validate_checkout_validation(code)
        elif task_id == "finance_report_py":
            errors = validate_finance_report(code)
        elif task_id == "research_priority_py":
            errors = validate_research_priority(code)
        else:
            raise ValueError(f"Unknown code task: {task_id}")
        return {"passed": not errors, "errors": errors}
    except Exception as exc:
        return {"passed": False, "errors": [f"exception:{type(exc).__name__}:{exc}"]}


def collect(args: argparse.Namespace) -> None:
    output = {
        "service": args.service,
        "base_url": args.base_url,
        "model": args.model,
        "seed": args.seed,
        "structured_tasks": [],
        "code_tasks": [],
    }

    for task in STRUCTURED_TASKS:
        default_run = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=task["prompt"],
            max_tokens=task["max_tokens"],
            seed=args.seed,
            greedy=False,
        )
        greedy_run_1 = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=task["prompt"],
            max_tokens=task["max_tokens"],
            seed=args.seed,
            greedy=True,
        )
        greedy_run_2 = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=task["prompt"],
            max_tokens=task["max_tokens"],
            seed=args.seed,
            greedy=True,
        )
        structured_item = {
            "id": task["id"],
            "default": {
                **default_run,
                "validation": validate_structured(task["id"], default_run["text"], default_run["finish_reason"]),
            },
            "greedy_1": {
                **greedy_run_1,
                "validation": validate_structured(task["id"], greedy_run_1["text"], greedy_run_1["finish_reason"]),
            },
            "greedy_2": {
                **greedy_run_2,
                "validation": validate_structured(task["id"], greedy_run_2["text"], greedy_run_2["finish_reason"]),
            },
        }
        output["structured_tasks"].append(structured_item)
        print(
            json.dumps(
                {
                    "service": args.service,
                    "task": task["id"],
                    "kind": "structured",
                    "default_passed": structured_item["default"]["validation"]["passed"],
                    "greedy_1_passed": structured_item["greedy_1"]["validation"]["passed"],
                    "greedy_2_passed": structured_item["greedy_2"]["validation"]["passed"],
                },
                ensure_ascii=True,
            ),
            flush=True,
        )

    for task in CODE_TASKS:
        greedy_run_1 = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=task["prompt"],
            max_tokens=task["max_tokens"],
            seed=args.seed,
            greedy=True,
        )
        greedy_run_2 = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=task["prompt"],
            max_tokens=task["max_tokens"],
            seed=args.seed,
            greedy=True,
        )
        code_item = {
            "id": task["id"],
            "greedy_1": {
                **greedy_run_1,
                "validation": validate_code(task["id"], greedy_run_1["text"], greedy_run_1["finish_reason"]),
            },
            "greedy_2": {
                **greedy_run_2,
                "validation": validate_code(task["id"], greedy_run_2["text"], greedy_run_2["finish_reason"]),
            },
        }
        output["code_tasks"].append(code_item)
        print(
            json.dumps(
                {
                    "service": args.service,
                    "task": task["id"],
                    "kind": "code",
                    "greedy_1_passed": code_item["greedy_1"]["validation"]["passed"],
                    "greedy_2_passed": code_item["greedy_2"]["validation"]["passed"],
                },
                ensure_ascii=True,
            ),
            flush=True,
        )

    Path(args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {args.output}")


def compare_items(left: dict, right: dict, mode_names: list[str]) -> dict:
    diff = {"id": left["id"]}
    for mode in mode_names:
        diff[mode] = {
            "left_passed": left[mode]["validation"]["passed"],
            "right_passed": right[mode]["validation"]["passed"],
            "left_finish_reason": left[mode]["finish_reason"],
            "right_finish_reason": right[mode]["finish_reason"],
        }
    return diff


def count_passed(items: list[dict], modes: list[str]) -> dict[str, int]:
    counts = {mode: 0 for mode in modes}
    for item in items:
        for mode in modes:
            if item[mode]["validation"]["passed"]:
                counts[mode] += 1
    return counts


def count_self_exact(items: list[dict], a: str, b: str) -> int:
    total = 0
    for item in items:
        if normalize_text(item[a]["text"]) == normalize_text(item[b]["text"]):
            total += 1
    return total


def count_cross_exact(left_items: list[dict], right_items: list[dict], mode: str) -> int:
    total = 0
    right_map = {item["id"]: item for item in right_items}
    for item in left_items:
        peer = right_map[item["id"]]
        if normalize_text(item[mode]["text"]) == normalize_text(peer[mode]["text"]):
            total += 1
    return total


def compare(args: argparse.Namespace) -> None:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))

    baseline_structured = baseline["structured_tasks"]
    candidate_structured = candidate["structured_tasks"]
    baseline_code = baseline["code_tasks"]
    candidate_code = candidate["code_tasks"]

    structured_modes = ["default", "greedy_1", "greedy_2"]
    code_modes = ["greedy_1", "greedy_2"]

    result = {
        "baseline_service": baseline["service"],
        "candidate_service": candidate["service"],
        "summary": {
            "baseline_structured_passes": count_passed(baseline_structured, structured_modes),
            "candidate_structured_passes": count_passed(candidate_structured, structured_modes),
            "baseline_code_passes": count_passed(baseline_code, code_modes),
            "candidate_code_passes": count_passed(candidate_code, code_modes),
            "baseline_structured_self_exact": count_self_exact(baseline_structured, "greedy_1", "greedy_2"),
            "candidate_structured_self_exact": count_self_exact(candidate_structured, "greedy_1", "greedy_2"),
            "baseline_code_self_exact": count_self_exact(baseline_code, "greedy_1", "greedy_2"),
            "candidate_code_self_exact": count_self_exact(candidate_code, "greedy_1", "greedy_2"),
            "cross_service_structured_greedy_exact": count_cross_exact(
                baseline_structured, candidate_structured, "greedy_1"
            ),
            "cross_service_code_greedy_exact": count_cross_exact(
                baseline_code, candidate_code, "greedy_1"
            ),
        },
        "structured_diffs": [],
        "code_diffs": [],
    }

    candidate_structured_map = {item["id"]: item for item in candidate_structured}
    for item in baseline_structured:
        result["structured_diffs"].append(
            compare_items(item, candidate_structured_map[item["id"]], structured_modes)
        )

    candidate_code_map = {item["id"]: item for item in candidate_code}
    for item in baseline_code:
        result["code_diffs"].append(compare_items(item, candidate_code_map[item["id"]], code_modes))

    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=True))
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
