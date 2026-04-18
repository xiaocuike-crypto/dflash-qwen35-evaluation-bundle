# Quality-First Crossover Report for DFlash spec=6

Date: 2026-04-18

## 1. Protocol

This run applies a quality-first evaluation rule:

1. First check quality non-inferiority.
2. Only compare latency after the quality gate passes.
3. Control GPU unit variance by letting baseline and candidate each run on both GPUs.

Executed blocks:

- Same-config baseline GPU variance test on GPU0 vs GPU1 using concurrent greedy stress
- Same-config DFlash spec=6 GPU variance test on GPU0 vs GPU1 using concurrent greedy stress
- Cross-over phase A: candidate on GPU0, baseline on GPU1
- Cross-over phase B: candidate on GPU1, baseline on GPU0
- In each cross-over phase: objective real tasks, long-code repeat-default, concurrent default stress, concurrent greedy stress

## 2. GPU Variance

- Baseline same-config average latency gap across GPUs: 1.048s (8.54%)
- Baseline same-config p95 latency gap across GPUs: 1.865s (8.66%)
- Candidate same-config average latency gap across GPUs: 0.063s (1.21%)
- Candidate same-config p95 latency gap across GPUs: 0.08s (1.16%)

## 3. Cross-Over Summary

- Objective real tasks total passes: baseline 35, candidate 35
- Long-code repeat pass rate: baseline 14/18 (77.78%), candidate 13/18 (72.22%)
- Concurrent default pass rate: baseline 34/42 (80.95%), candidate 33/42 (78.57%)
- Concurrent greedy pass rate: baseline 42/42 (100.0%), candidate 41/42 (97.62%)
- Concurrent default avg latency: baseline 13.511s, candidate 5.553s
- Concurrent default p95 latency: baseline 24.044s, candidate 8.093s
- Concurrent greedy avg latency: baseline 12.575s, candidate 5.112s
- Concurrent greedy p95 latency: baseline 22.352s, candidate 6.765s

## 4. Quality Gate

- Objective real tasks hard gate: True
- Concurrent greedy hard gate: False
- Long-code soft gate: False
- Concurrent default soft gate: True
- Truncation soft gate: True
- Overall quality-first verdict: False

## 5. Current Recommendation

- DFlash spec=6 does not pass the current quality-first gate.
- Under a quality-first policy it should not be selected as the production default yet.

## 6. Artifacts

- JSON report: `/tmp/qfirst_spec6_full_report.json`
