# Quality-First Crossover Report for DFlash spec=8

Date: 2026-04-18

## 1. Protocol

This run applies a quality-first evaluation rule:

1. First check quality non-inferiority.
2. Only compare latency after the quality gate passes.
3. Control GPU unit variance by letting baseline and candidate each run on both GPUs.

Executed blocks:

- Same-config baseline GPU variance test on GPU0 vs GPU1 using concurrent greedy stress
- Same-config DFlash spec=8 GPU variance test on GPU0 vs GPU1 using concurrent greedy stress
- Cross-over phase A: candidate on GPU0, baseline on GPU1
- Cross-over phase B: candidate on GPU1, baseline on GPU0
- In each cross-over phase: objective real tasks, long-code repeat-default, concurrent default stress, concurrent greedy stress

## 2. GPU Variance

- Baseline same-config average latency gap across GPUs: 0.992s (8.05%)
- Baseline same-config p95 latency gap across GPUs: 2.085s (9.73%)
- Candidate same-config average latency gap across GPUs: 0.502s (10.54%)
- Candidate same-config p95 latency gap across GPUs: 0.868s (14.3%)

## 3. Cross-Over Summary

- Objective real tasks total passes: baseline 35, candidate 36
- Long-code repeat pass rate: baseline 18/18 (100.0%), candidate 14/18 (77.78%)
- Concurrent default pass rate: baseline 35/42 (83.33%), candidate 36/42 (85.71%)
- Concurrent greedy pass rate: baseline 41/42 (97.62%), candidate 42/42 (100.0%)
- Concurrent default avg latency: baseline 13.566s, candidate 5.034s
- Concurrent default p95 latency: baseline 23.82s, candidate 6.881s
- Concurrent greedy avg latency: baseline 12.652s, candidate 4.748s
- Concurrent greedy p95 latency: baseline 22.224s, candidate 6.007s

## 4. Quality Gate

- Objective real tasks hard gate: True
- Concurrent greedy hard gate: True
- Long-code soft gate: False
- Concurrent default soft gate: True
- Truncation soft gate: True
- Overall quality-first verdict: False

## 5. Current Recommendation

- DFlash spec=8 does not pass the current quality-first gate.
- Under a quality-first policy it should not be selected as the production default yet.

## 6. Artifacts

- JSON report: `/tmp/qfirst_spec8_full_report.json`
