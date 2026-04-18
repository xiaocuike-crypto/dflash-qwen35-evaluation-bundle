# Quality-First Crossover Report for DFlash spec=15

Date: 2026-04-18

## 1. Protocol

This run applies a quality-first evaluation rule:

1. First check quality non-inferiority.
2. Only compare latency after the quality gate passes.
3. Control GPU unit variance by letting baseline and candidate each run on both GPUs.

Executed blocks:

- Same-config baseline GPU variance test on GPU0 vs GPU1 using concurrent greedy stress
- Same-config DFlash spec=15 GPU variance test on GPU0 vs GPU1 using concurrent greedy stress
- Cross-over phase A: candidate on GPU0, baseline on GPU1
- Cross-over phase B: candidate on GPU1, baseline on GPU0
- In each cross-over phase: objective real tasks, long-code repeat-default, concurrent default stress, concurrent greedy stress

## 2. GPU Variance

- Baseline same-config average latency gap across GPUs: 0.882s (7.2%)
- Baseline same-config p95 latency gap across GPUs: 1.615s (7.56%)
- Candidate same-config average latency gap across GPUs: 0.093s (2.08%)
- Candidate same-config p95 latency gap across GPUs: 0.422s (7.8%)

## 3. Cross-Over Summary

- Objective real tasks total passes: baseline 36, candidate 35
- Long-code repeat pass rate: baseline 16/18 (88.89%), candidate 13/18 (72.22%)
- Concurrent default pass rate: baseline 36/42 (85.71%), candidate 36/42 (85.71%)
- Concurrent greedy pass rate: baseline 41/42 (97.62%), candidate 41/42 (97.62%)
- Concurrent default avg latency: baseline 13.822s, candidate 4.729s
- Concurrent default p95 latency: baseline 24.212s, candidate 5.787s
- Concurrent greedy avg latency: baseline 12.826s, candidate 4.422s
- Concurrent greedy p95 latency: baseline 22.611s, candidate 5.489s

## 4. Quality Gate

- Objective real tasks hard gate: False
- Concurrent greedy hard gate: True
- Long-code soft gate: False
- Concurrent default soft gate: True
- Truncation soft gate: True
- Overall quality-first verdict: False

## 5. Current Recommendation

- DFlash spec=15 does not pass the current quality-first gate.
- Under a quality-first policy it should not be selected as the production default yet.

## 6. Artifacts

- JSON report: `/tmp/qfirst_spec15_full_report.json`
