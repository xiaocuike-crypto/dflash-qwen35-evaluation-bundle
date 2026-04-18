# DFlash on Qwen3.5-27B-FP8: Evaluation Bundle

This repository packages a full evaluation record for running **DFlash speculative decoding** on **Qwen3.5-27B-FP8** with **vLLM** in a dual-GPU local environment.

It includes:

- deployment and environment notes
- benchmark and A/B evaluation scripts
- raw JSON and Markdown result artifacts
- a quality-first crossover protocol designed to control for GPU-to-GPU variance
- an evidence-based conclusion on whether DFlash is ready to replace the baseline path in production

Chinese version: [README.zh-CN.md](README.zh-CN.md)

## Quick Links

- Chinese overview: [README.zh-CN.md](README.zh-CN.md)
- Environment snapshot: [environment/ENVIRONMENT.md](environment/ENVIRONMENT.md)
- Quality-first protocol: [docs/quality_first_test_protocol_20260418.md](docs/quality_first_test_protocol_20260418.md)
- Closest candidate report: [raw_results/qfirst_spec8_full_report.md](raw_results/qfirst_spec8_full_report.md)
- Token sweep summary: [docs/dflash_spec_tokens_curve_20260418.md](docs/dflash_spec_tokens_curve_20260418.md)
- Third-party attribution: [THIRD_PARTY.md](THIRD_PARTY.md)
- Citation metadata: [CITATION.cff](CITATION.cff)
- Release notes: [CHANGELOG.md](CHANGELOG.md)

## Overview

The goal of this evaluation was not just to ask whether DFlash is faster, but whether it is fast **without introducing unacceptable quality regressions**.

The work progressed in stages:

1. Bring up Qwen3.5-27B-FP8 with DFlash in the existing `VLLM_Qwen35` environment.
2. Verify basic throughput gains on realistic single-request tasks.
3. Run objective A/B checks on structured outputs and executable code tasks.
4. Sweep `num_speculative_tokens` to understand the speed/stability tradeoff.
5. Move to a stricter quality-first protocol with dual-GPU crossover testing.

## Headline Findings

As of **April 18, 2026**, the current evidence supports the following conclusions:

1. DFlash is successfully integrated and operational with the Qwen3.5-specific drafter model.
2. DFlash provides real speedups, but the gain depends heavily on task type.
3. On open-ended single-request realistic tasks, observed speedups were roughly `1.19x` to `1.49x`.
4. Structured tasks, long code generation, and concurrent workloads often showed larger latency gains.
5. Early broad testing did not show clear systematic objective accuracy loss.
6. Under the stricter quality-first crossover protocol, the tested candidates `spec=6`, `spec=8`, and `spec=15` all failed the final production-default gate.
7. The dominant blocker is not short structured work. It is **long-code stability under default sampling**.
8. The closest candidate so far is `spec=8`, but it still needs additional long-code-focused decoding tests before it could be considered production-ready.

## Current Recommendation

If your policy is **quality first, speed second**, the current recommendation is:

- do **not** switch DFlash to the default production path yet

If your policy is to keep exploring the best candidate:

- prioritize `spec=8`
- run long-code-only decoding sweeps
- test whether conservative decoding settings can reduce the observed instability

## Why This Bundle Exists

This repository is designed to be a public-facing evaluation package rather than just a loose collection of temporary files.

It separates:

- curated documentation
- environment snapshots
- raw experiment outputs
- script snapshots used during the evaluation
- upstream reference materials for the main model and DFlash drafter

That makes it easier to:

- audit the testing process
- reproduce the main evaluation logic
- understand where earlier optimistic impressions differed from the stricter final conclusion

## Repository Layout

```text
dflash_qwen35_open_eval_20260418/
├── README.md
├── README.zh-CN.md
├── docs/
├── environment/
├── raw_results/
├── references/
└── scripts_snapshot/
```

Key directories:

- `docs/`
  - curated reports and protocol documents
- `environment/`
  - environment snapshot for the test machine and software stack
- `raw_results/`
  - raw JSON, Markdown reports, and selected logs copied from the original run outputs
- `references/`
  - model configuration snapshots and upstream DFlash reference files
- `scripts_snapshot/`
  - the evaluation scripts and launch scripts used in this test cycle

## What To Read First

Start with these files:

1. [environment/ENVIRONMENT.md](environment/ENVIRONMENT.md)
2. [docs/quality_first_test_protocol_20260418.md](docs/quality_first_test_protocol_20260418.md)
3. [raw_results/qfirst_spec8_full_report.md](raw_results/qfirst_spec8_full_report.md)
4. [docs/dflash_spec_tokens_curve_20260418.md](docs/dflash_spec_tokens_curve_20260418.md)
5. [docs/dflash_qwen35_test_report_20260418.md](docs/dflash_qwen35_test_report_20260418.md)

Suggested reading logic:

- read the protocol first to understand the evaluation standard
- read the `spec=8` crossover report because it is the closest candidate to passing
- read the token-curve summary to understand why `6~8` looked like the stability region and `15` looked like the speed region
- read the broader process report for the full historical context

## Final Interpretation

This project should not be summarized as “DFlash is bad” or “DFlash is unusable.”

The more defensible interpretation is:

- DFlash is working
- DFlash is faster
- DFlash is not yet ready to replace the baseline as the default path under a strict quality-first standard
- the main unresolved issue is long-code stability, not broad catastrophic quality collapse

That distinction matters, because it suggests a realistic next step:

- shadow deployment
- canary deployment
- fallback-backed routing
- targeted decoding sweeps for long-code tasks

## Reproduction Notes

This repository does **not** include the model weights themselves.

To reproduce the experiments on another machine, you still need:

- `Qwen3.5-27B-FP8`
- `Qwen3.5-27B-DFlash`
- a vLLM build that supports both Qwen3.5 and DFlash

The most important script snapshots for reproduction are:

- `scripts_snapshot/start_qwen35.sh`
- `scripts_snapshot/start_qwen35_dflash.sh`
- `scripts_snapshot/quality_first_crossover.py`
- `scripts_snapshot/quality_ab_real_tasks.py`
- `scripts_snapshot/quality_ab_codegen_long.py`
- `scripts_snapshot/stress_ab_concurrent.py`

## Scope Boundary

This bundle supports the following claims:

- DFlash was integrated successfully in this environment
- real speedups were observed
- the speedup varied by workload
- no simple “parameter mismatch” explanation accounts for the final long-code gap
- the current tested configs still fail the quality-first production gate

This bundle does **not** support stronger claims such as:

- DFlash is already a lossless replacement for the baseline
- DFlash always delivers multi-x gains on every workload
- the current tested config is already the production-optimal config

## License

Unless noted otherwise, the original code, documentation, and generated evaluation material in this repository are released under the [MIT License](LICENSE).

This repository also includes third-party reference files copied from upstream model directories. Those files retain their own upstream licensing and attribution requirements. See [THIRD_PARTY.md](THIRD_PARTY.md).

## Citation

If you use this evaluation bundle in a paper, blog post, benchmark discussion, or internal report, use the metadata in [CITATION.cff](CITATION.cff).

For upstream DFlash research, also cite the original paper referenced in [references/upstream/README.md](references/upstream/README.md).

## Contributing

This repository is primarily an archived evaluation bundle, not a general-purpose software project. Small corrections and documentation fixes are appropriate. For contribution scope and review expectations, see [CONTRIBUTING.md](CONTRIBUTING.md).
