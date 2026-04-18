#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
START_BASELINE = SCRIPT_DIR / "start_qwen35.sh"
START_DFLASH = SCRIPT_DIR / "start_qwen35_dflash.sh"
REAL_TASKS = SCRIPT_DIR / "quality_ab_real_tasks.py"
LONG_CODE = SCRIPT_DIR / "quality_ab_codegen_long.py"
STRESS = SCRIPT_DIR / "stress_ab_concurrent.py"

MODEL_NAME = "MiniMax-M2.5"
LOCALHOST = "127.0.0.1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-spec", type=int, default=6)
    parser.add_argument("--output-prefix", default="/tmp/qfirst_spec6")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--stress-repeats", type=int, default=3)
    parser.add_argument("--longcode-repeats", type=int, default=3)
    return parser.parse_args()


def run_checked(cmd: list[str], *, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=SCRIPT_DIR, env=env, check=True, text=True, capture_output=True)


def stop_servers() -> None:
    for pattern in ("vllm.entrypoints.openai.api_server", "VLLM::EngineCore"):
        subprocess.run(["pkill", "-f", pattern], check=False, text=True, capture_output=True)
    time.sleep(8)


def health_url(port: int) -> str:
    return f"http://{LOCALHOST}:{port}/health"


def wait_health(port: int, timeout_sec: int = 420) -> None:
    deadline = time.time() + timeout_sec
    last_error = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url(port), timeout=5) as resp:
                if 200 <= resp.status < 300:
                    return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        time.sleep(2)
    raise RuntimeError(f"Service on port {port} did not become healthy: {last_error}")


def start_service(*, kind: str, gpu: int, port: int, spec: int | None, log_path: Path) -> tuple[subprocess.Popen, object]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["QWEN35_PORT"] = str(port)
    if kind == "dflash":
        env["QWEN35_DFLASH_NUM_SPECULATIVE_TOKENS"] = str(spec)
        cmd = ["bash", str(START_DFLASH)]
    else:
        env.pop("QWEN35_DFLASH_NUM_SPECULATIVE_TOKENS", None)
        cmd = ["bash", str(START_BASELINE)]
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=SCRIPT_DIR,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
        text=True,
    )
    return proc, log_file


def terminate_proc(proc: subprocess.Popen | None, log_file: object | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    if log_file is not None:
        log_file.close()


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 3)
    index = math.ceil(q * len(sorted_values)) - 1
    index = max(0, min(index, len(sorted_values) - 1))
    return round(sorted_values[index], 3)


def raw_latency_summary(results: list[dict]) -> dict:
    latencies = sorted(float(item["latency_sec"]) for item in results)
    passed = sum(1 for item in results if item["validation"]["passed"])
    total = len(results)
    length_finishes = sum(1 for item in results if item.get("finish_reason") == "length")
    return {
        "passed": passed,
        "total": total,
        "pass_rate": round(100.0 * passed / total, 2) if total else 0.0,
        "length_finishes": length_finishes,
        "avg_latency_sec": round(statistics.fmean(latencies), 3) if latencies else 0.0,
        "p50_latency_sec": percentile(latencies, 0.50),
        "p95_latency_sec": percentile(latencies, 0.95),
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_real_tasks(compare_path: Path) -> dict:
    data = load_json(compare_path)
    summary = data["summary"]
    baseline_total = (
        summary["baseline_structured_passes"]["default"]
        + summary["baseline_structured_passes"]["greedy_1"]
        + summary["baseline_structured_passes"]["greedy_2"]
        + summary["baseline_code_passes"]["greedy_1"]
        + summary["baseline_code_passes"]["greedy_2"]
    )
    candidate_total = (
        summary["candidate_structured_passes"]["default"]
        + summary["candidate_structured_passes"]["greedy_1"]
        + summary["candidate_structured_passes"]["greedy_2"]
        + summary["candidate_code_passes"]["greedy_1"]
        + summary["candidate_code_passes"]["greedy_2"]
    )
    return {
        "baseline_total_passes": baseline_total,
        "candidate_total_passes": candidate_total,
        "baseline_summary": summary,
        "candidate_summary": summary,
    }


def summarize_longcode(path: Path) -> dict:
    data = load_json(path)
    task_summaries = {}
    all_runs = []
    for task in data["tasks"]:
        task_summaries[task["id"]] = raw_latency_summary(task["runs"])
        all_runs.extend(task["runs"])
    return {"overall": raw_latency_summary(all_runs), "by_task": task_summaries}


def summarize_stress(path: Path) -> dict:
    data = load_json(path)
    return {"overall": raw_latency_summary(data["results"])}


def gpu_variance(left: dict, right: dict) -> dict:
    left_avg = left["overall"]["avg_latency_sec"]
    right_avg = right["overall"]["avg_latency_sec"]
    left_p95 = left["overall"]["p95_latency_sec"]
    right_p95 = right["overall"]["p95_latency_sec"]
    avg_gap = round(abs(left_avg - right_avg), 3)
    p95_gap = round(abs(left_p95 - right_p95), 3)
    avg_gap_pct = round(100.0 * avg_gap / min(left_avg, right_avg), 2) if min(left_avg, right_avg) else 0.0
    p95_gap_pct = round(100.0 * p95_gap / min(left_p95, right_p95), 2) if min(left_p95, right_p95) else 0.0
    return {
        "avg_latency_gap_sec": avg_gap,
        "avg_latency_gap_pct": avg_gap_pct,
        "p95_latency_gap_sec": p95_gap,
        "p95_latency_gap_pct": p95_gap_pct,
    }


def run_variance_block(*, label: str, service_kind: str, spec: int | None, prefix: str) -> dict:
    print(f"[variance] start label={label} service={service_kind} spec={spec}", flush=True)
    stop_servers()
    proc0 = log0 = proc1 = log1 = None
    try:
        proc0, log0 = start_service(
            kind=service_kind,
            gpu=0,
            port=8000,
            spec=spec,
            log_path=Path(f"/tmp/{prefix}_{label}_gpu0.log"),
        )
        proc1, log1 = start_service(
            kind=service_kind,
            gpu=1,
            port=8001,
            spec=spec,
            log_path=Path(f"/tmp/{prefix}_{label}_gpu1.log"),
        )
        wait_health(8000)
        wait_health(8001)
        print(f"[variance] services ready for {label}", flush=True)

        out0 = Path(f"/tmp/{prefix}_{label}_gpu0_stress_greedy.json")
        out1 = Path(f"/tmp/{prefix}_{label}_gpu1_stress_greedy.json")
        run_checked(
            [
                "python3",
                str(STRESS),
                "collect",
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model",
                MODEL_NAME,
                "--service",
                f"{label}_gpu0_greedy",
                "--concurrency",
                "4",
                "--repeats",
                "3",
                "--greedy",
                "--output",
                str(out0),
            ]
        )
        run_checked(
            [
                "python3",
                str(STRESS),
                "collect",
                "--base-url",
                "http://127.0.0.1:8001/v1",
                "--model",
                MODEL_NAME,
                "--service",
                f"{label}_gpu1_greedy",
                "--concurrency",
                "4",
                "--repeats",
                "3",
                "--greedy",
                "--output",
                str(out1),
            ]
        )
        summary0 = summarize_stress(out0)
        summary1 = summarize_stress(out1)
        print(f"[variance] completed label={label}", flush=True)
        return {
            "gpu0": summary0,
            "gpu1": summary1,
            "variance": gpu_variance(summary0, summary1),
        }
    finally:
        terminate_proc(proc0, log0)
        terminate_proc(proc1, log1)
        stop_servers()


def run_crossover_phase(
    *,
    phase_name: str,
    candidate_spec: int,
    candidate_gpu: int,
    baseline_gpu: int,
    prefix: str,
    stress_repeats: int,
    longcode_repeats: int,
) -> dict:
    print(
        f"[crossover] start {phase_name}: candidate_gpu={candidate_gpu} baseline_gpu={baseline_gpu} spec={candidate_spec}",
        flush=True,
    )
    stop_servers()
    proc_base = log_base = proc_cand = log_cand = None
    try:
        proc_cand, log_cand = start_service(
            kind="dflash",
            gpu=candidate_gpu,
            port=8000,
            spec=candidate_spec,
            log_path=Path(f"/tmp/{prefix}_{phase_name}_candidate.log"),
        )
        proc_base, log_base = start_service(
            kind="baseline",
            gpu=baseline_gpu,
            port=8001,
            spec=None,
            log_path=Path(f"/tmp/{prefix}_{phase_name}_baseline.log"),
        )
        wait_health(8000)
        wait_health(8001)
        print(f"[crossover] services ready for {phase_name}", flush=True)

        real_base = Path(f"/tmp/{prefix}_{phase_name}_real_baseline.json")
        real_cand = Path(f"/tmp/{prefix}_{phase_name}_real_candidate.json")
        real_cmp = Path(f"/tmp/{prefix}_{phase_name}_real_compare.json")
        run_checked(
            [
                "python3",
                str(REAL_TASKS),
                "collect",
                "--base-url",
                "http://127.0.0.1:8001/v1",
                "--model",
                MODEL_NAME,
                "--service",
                f"baseline_{phase_name}",
                "--output",
                str(real_base),
            ]
        )
        print(f"[crossover] real tasks done for {phase_name}", flush=True)
        run_checked(
            [
                "python3",
                str(REAL_TASKS),
                "collect",
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model",
                MODEL_NAME,
                "--service",
                f"candidate_{phase_name}",
                "--output",
                str(real_cand),
            ]
        )
        print(f"[crossover] long-code repeat done for {phase_name}", flush=True)
        run_checked(
            [
                "python3",
                str(REAL_TASKS),
                "compare",
                "--baseline",
                str(real_base),
                "--candidate",
                str(real_cand),
                "--output",
                str(real_cmp),
            ]
        )

        long_base = Path(f"/tmp/{prefix}_{phase_name}_long_baseline.json")
        long_cand = Path(f"/tmp/{prefix}_{phase_name}_long_candidate.json")
        run_checked(
            [
                "python3",
                str(LONG_CODE),
                "repeat-default",
                "--base-url",
                "http://127.0.0.1:8001/v1",
                "--model",
                MODEL_NAME,
                "--service",
                f"baseline_long_{phase_name}",
                "--repeats",
                str(longcode_repeats),
                "--output",
                str(long_base),
            ]
        )
        run_checked(
            [
                "python3",
                str(LONG_CODE),
                "repeat-default",
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model",
                MODEL_NAME,
                "--service",
                f"candidate_long_{phase_name}",
                "--repeats",
                str(longcode_repeats),
                "--output",
                str(long_cand),
            ]
        )

        stress_default_base = Path(f"/tmp/{prefix}_{phase_name}_stress_default_baseline.json")
        stress_default_cand = Path(f"/tmp/{prefix}_{phase_name}_stress_default_candidate.json")
        stress_greedy_base = Path(f"/tmp/{prefix}_{phase_name}_stress_greedy_baseline.json")
        stress_greedy_cand = Path(f"/tmp/{prefix}_{phase_name}_stress_greedy_candidate.json")
        run_checked(
            [
                "python3",
                str(STRESS),
                "collect",
                "--base-url",
                "http://127.0.0.1:8001/v1",
                "--model",
                MODEL_NAME,
                "--service",
                f"baseline_stress_default_{phase_name}",
                "--concurrency",
                "4",
                "--repeats",
                str(stress_repeats),
                "--output",
                str(stress_default_base),
            ]
        )
        run_checked(
            [
                "python3",
                str(STRESS),
                "collect",
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model",
                MODEL_NAME,
                "--service",
                f"candidate_stress_default_{phase_name}",
                "--concurrency",
                "4",
                "--repeats",
                str(stress_repeats),
                "--output",
                str(stress_default_cand),
            ]
        )
        run_checked(
            [
                "python3",
                str(STRESS),
                "collect",
                "--base-url",
                "http://127.0.0.1:8001/v1",
                "--model",
                MODEL_NAME,
                "--service",
                f"baseline_stress_greedy_{phase_name}",
                "--concurrency",
                "4",
                "--repeats",
                str(stress_repeats),
                "--greedy",
                "--output",
                str(stress_greedy_base),
            ]
        )
        run_checked(
            [
                "python3",
                str(STRESS),
                "collect",
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model",
                MODEL_NAME,
                "--service",
                f"candidate_stress_greedy_{phase_name}",
                "--concurrency",
                "4",
                "--repeats",
                str(stress_repeats),
                "--greedy",
                "--output",
                str(stress_greedy_cand),
            ]
        )
        print(f"[crossover] stress default/greedy done for {phase_name}", flush=True)

        return {
            "phase": phase_name,
            "candidate_gpu": candidate_gpu,
            "baseline_gpu": baseline_gpu,
            "real_tasks": summarize_real_tasks(real_cmp),
            "longcode_baseline": summarize_longcode(long_base),
            "longcode_candidate": summarize_longcode(long_cand),
            "stress_default_baseline": summarize_stress(stress_default_base),
            "stress_default_candidate": summarize_stress(stress_default_cand),
            "stress_greedy_baseline": summarize_stress(stress_greedy_base),
            "stress_greedy_candidate": summarize_stress(stress_greedy_cand),
        }
    finally:
        terminate_proc(proc_base, log_base)
        terminate_proc(proc_cand, log_cand)
        stop_servers()


def combine_phase_metrics(phases: list[dict], left_key: str, right_key: str) -> dict:
    left_runs = []
    right_runs = []
    for phase in phases:
        left_runs.append(phase[left_key]["overall"])
        right_runs.append(phase[right_key]["overall"])
    left_passed = sum(item["passed"] for item in left_runs)
    left_total = sum(item["total"] for item in left_runs)
    right_passed = sum(item["passed"] for item in right_runs)
    right_total = sum(item["total"] for item in right_runs)
    return {
        "baseline_passed": left_passed,
        "baseline_total": left_total,
        "candidate_passed": right_passed,
        "candidate_total": right_total,
        "baseline_pass_rate": round(100.0 * left_passed / left_total, 2) if left_total else 0.0,
        "candidate_pass_rate": round(100.0 * right_passed / right_total, 2) if right_total else 0.0,
        "baseline_avg_latency_sec": round(statistics.fmean(item["avg_latency_sec"] for item in left_runs), 3),
        "candidate_avg_latency_sec": round(statistics.fmean(item["avg_latency_sec"] for item in right_runs), 3),
        "baseline_p95_latency_sec": round(statistics.fmean(item["p95_latency_sec"] for item in left_runs), 3),
        "candidate_p95_latency_sec": round(statistics.fmean(item["p95_latency_sec"] for item in right_runs), 3),
        "baseline_length_finishes": sum(item["length_finishes"] for item in left_runs),
        "candidate_length_finishes": sum(item["length_finishes"] for item in right_runs),
    }


def combine_real_tasks(phases: list[dict]) -> dict:
    baseline_total = sum(phase["real_tasks"]["baseline_total_passes"] for phase in phases)
    candidate_total = sum(phase["real_tasks"]["candidate_total_passes"] for phase in phases)
    return {
        "baseline_total_passes": baseline_total,
        "candidate_total_passes": candidate_total,
    }


def evaluate_quality_gate(*, real_tasks: dict, longcode: dict, stress_default: dict, stress_greedy: dict) -> dict:
    verdicts = {
        "real_tasks_hard_gate": real_tasks["candidate_total_passes"] >= real_tasks["baseline_total_passes"],
        "stress_greedy_hard_gate": stress_greedy["candidate_passed"] >= stress_greedy["baseline_passed"],
        "longcode_soft_gate": longcode["candidate_pass_rate"] + 5.0 >= longcode["baseline_pass_rate"],
        "stress_default_soft_gate": stress_default["candidate_pass_rate"] + 10.0 >= stress_default["baseline_pass_rate"],
        "truncation_soft_gate": stress_default["candidate_length_finishes"] <= stress_default["baseline_length_finishes"] + 2,
    }
    verdicts["overall_pass"] = all(verdicts.values())
    return verdicts


def write_markdown(path: Path, report: dict) -> None:
    variance_baseline = report["variance"]["baseline_greedy"]
    variance_candidate = report["variance"]["candidate_greedy"]
    crossover = report["crossover"]
    gate = report["quality_gate"]
    lines = [
        f"# Quality-First Crossover Report for DFlash spec={report['candidate_spec']}",
        "",
        f"Date: {report['date']}",
        "",
        "## 1. Protocol",
        "",
        "This run applies a quality-first evaluation rule:",
        "",
        "1. First check quality non-inferiority.",
        "2. Only compare latency after the quality gate passes.",
        "3. Control GPU unit variance by letting baseline and candidate each run on both GPUs.",
        "",
        "Executed blocks:",
        "",
        "- Same-config baseline GPU variance test on GPU0 vs GPU1 using concurrent greedy stress",
        f"- Same-config DFlash spec={report['candidate_spec']} GPU variance test on GPU0 vs GPU1 using concurrent greedy stress",
        f"- Cross-over phase A: candidate on GPU0, baseline on GPU1",
        f"- Cross-over phase B: candidate on GPU1, baseline on GPU0",
        "- In each cross-over phase: objective real tasks, long-code repeat-default, concurrent default stress, concurrent greedy stress",
        "",
        "## 2. GPU Variance",
        "",
        f"- Baseline same-config average latency gap across GPUs: {variance_baseline['variance']['avg_latency_gap_sec']}s ({variance_baseline['variance']['avg_latency_gap_pct']}%)",
        f"- Baseline same-config p95 latency gap across GPUs: {variance_baseline['variance']['p95_latency_gap_sec']}s ({variance_baseline['variance']['p95_latency_gap_pct']}%)",
        f"- Candidate same-config average latency gap across GPUs: {variance_candidate['variance']['avg_latency_gap_sec']}s ({variance_candidate['variance']['avg_latency_gap_pct']}%)",
        f"- Candidate same-config p95 latency gap across GPUs: {variance_candidate['variance']['p95_latency_gap_sec']}s ({variance_candidate['variance']['p95_latency_gap_pct']}%)",
        "",
        "## 3. Cross-Over Summary",
        "",
        f"- Objective real tasks total passes: baseline {crossover['real_tasks']['baseline_total_passes']}, candidate {crossover['real_tasks']['candidate_total_passes']}",
        f"- Long-code repeat pass rate: baseline {crossover['longcode']['baseline_passed']}/{crossover['longcode']['baseline_total']} ({crossover['longcode']['baseline_pass_rate']}%), candidate {crossover['longcode']['candidate_passed']}/{crossover['longcode']['candidate_total']} ({crossover['longcode']['candidate_pass_rate']}%)",
        f"- Concurrent default pass rate: baseline {crossover['stress_default']['baseline_passed']}/{crossover['stress_default']['baseline_total']} ({crossover['stress_default']['baseline_pass_rate']}%), candidate {crossover['stress_default']['candidate_passed']}/{crossover['stress_default']['candidate_total']} ({crossover['stress_default']['candidate_pass_rate']}%)",
        f"- Concurrent greedy pass rate: baseline {crossover['stress_greedy']['baseline_passed']}/{crossover['stress_greedy']['baseline_total']} ({crossover['stress_greedy']['baseline_pass_rate']}%), candidate {crossover['stress_greedy']['candidate_passed']}/{crossover['stress_greedy']['candidate_total']} ({crossover['stress_greedy']['candidate_pass_rate']}%)",
        f"- Concurrent default avg latency: baseline {crossover['stress_default']['baseline_avg_latency_sec']}s, candidate {crossover['stress_default']['candidate_avg_latency_sec']}s",
        f"- Concurrent default p95 latency: baseline {crossover['stress_default']['baseline_p95_latency_sec']}s, candidate {crossover['stress_default']['candidate_p95_latency_sec']}s",
        f"- Concurrent greedy avg latency: baseline {crossover['stress_greedy']['baseline_avg_latency_sec']}s, candidate {crossover['stress_greedy']['candidate_avg_latency_sec']}s",
        f"- Concurrent greedy p95 latency: baseline {crossover['stress_greedy']['baseline_p95_latency_sec']}s, candidate {crossover['stress_greedy']['candidate_p95_latency_sec']}s",
        "",
        "## 4. Quality Gate",
        "",
        f"- Objective real tasks hard gate: {gate['real_tasks_hard_gate']}",
        f"- Concurrent greedy hard gate: {gate['stress_greedy_hard_gate']}",
        f"- Long-code soft gate: {gate['longcode_soft_gate']}",
        f"- Concurrent default soft gate: {gate['stress_default_soft_gate']}",
        f"- Truncation soft gate: {gate['truncation_soft_gate']}",
        f"- Overall quality-first verdict: {gate['overall_pass']}",
        "",
        "## 5. Current Recommendation",
        "",
    ]
    if gate["overall_pass"]:
        lines.extend(
            [
                f"- DFlash spec={report['candidate_spec']} passes the current quality-first gate.",
                "- Because quality is non-inferior under the current gate, speed can be treated as the secondary selector.",
            ]
        )
    else:
        lines.extend(
            [
                f"- DFlash spec={report['candidate_spec']} does not pass the current quality-first gate.",
                "- Under a quality-first policy it should not be selected as the production default yet.",
            ]
        )
    lines.extend(
        [
            "",
            "## 6. Artifacts",
            "",
            f"- JSON report: `{report['json_report']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    prefix = args.output_prefix
    report_json = Path(f"{prefix}_report.json")
    report_md = Path(f"{prefix}_report.md")

    print(f"[main] output prefix: {prefix}", flush=True)
    print(f"[main] candidate spec: {args.candidate_spec}", flush=True)

    variance_baseline = run_variance_block(
        label="baseline",
        service_kind="baseline",
        spec=None,
        prefix=Path(prefix).name,
    )
    variance_candidate = run_variance_block(
        label="candidate",
        service_kind="dflash",
        spec=args.candidate_spec,
        prefix=Path(prefix).name,
    )

    phase_a = run_crossover_phase(
        phase_name="phase_a",
        candidate_spec=args.candidate_spec,
        candidate_gpu=0,
        baseline_gpu=1,
        prefix=Path(prefix).name,
        stress_repeats=args.stress_repeats,
        longcode_repeats=args.longcode_repeats,
    )
    phase_b = run_crossover_phase(
        phase_name="phase_b",
        candidate_spec=args.candidate_spec,
        candidate_gpu=1,
        baseline_gpu=0,
        prefix=Path(prefix).name,
        stress_repeats=args.stress_repeats,
        longcode_repeats=args.longcode_repeats,
    )
    phases = [phase_a, phase_b]

    crossover_summary = {
        "real_tasks": combine_real_tasks(phases),
        "longcode": combine_phase_metrics(phases, "longcode_baseline", "longcode_candidate"),
        "stress_default": combine_phase_metrics(phases, "stress_default_baseline", "stress_default_candidate"),
        "stress_greedy": combine_phase_metrics(phases, "stress_greedy_baseline", "stress_greedy_candidate"),
    }
    print("[main] aggregation complete", flush=True)
    quality_gate = evaluate_quality_gate(
        real_tasks=crossover_summary["real_tasks"],
        longcode=crossover_summary["longcode"],
        stress_default=crossover_summary["stress_default"],
        stress_greedy=crossover_summary["stress_greedy"],
    )
    print(f"[main] quality gate verdict: {quality_gate['overall_pass']}", flush=True)

    report = {
        "date": time.strftime("%Y-%m-%d"),
        "candidate_spec": args.candidate_spec,
        "variance": {
            "baseline_greedy": variance_baseline,
            "candidate_greedy": variance_candidate,
        },
        "phases": phases,
        "crossover": crossover_summary,
        "quality_gate": quality_gate,
        "json_report": str(report_json),
    }
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown(report_md, report)
    print(f"[main] wrote {report_json}", flush=True)
    print(f"[main] wrote {report_md}", flush=True)

    stop_servers()
    proc = log_file = None
    try:
        proc, log_file = start_service(
            kind="dflash",
            gpu=0,
            port=8000,
            spec=15,
            log_path=Path(f"/tmp/{Path(prefix).name}_restore_spec15.log"),
        )
        wait_health(8000)
        print("[main] restored live dflash spec=15 on port 8000", flush=True)
    finally:
        # Keep the restored foreground child alive only while script runs; restart it outside if needed.
        # Do not kill here once healthy.
        if log_file is not None:
            log_file.close()

    print(json.dumps({"report_json": str(report_json), "report_md": str(report_md), "quality_gate": quality_gate}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
