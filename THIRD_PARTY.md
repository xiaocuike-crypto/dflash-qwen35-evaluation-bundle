# Third-Party Material

This repository is an evaluation bundle. It includes both original material created during the evaluation and a small set of copied third-party reference files.

## Included Third-Party Files

### `references/upstream/README.md`

- Source: `z-lab/Qwen3.5-27B-DFlash`
- Purpose: upstream DFlash model card and launch reference
- Upstream note: the copied file includes `license: mit` in its front matter

### `references/upstream/config.json`

- Source: local copy of `z-lab/Qwen3.5-27B-DFlash`
- Purpose: document the drafter architecture used in the evaluation

### `references/model_configs/config.json`

- Source: local copy of `Qwen3.5-27B-FP8`
- Purpose: record the tested target-model architecture snapshot

### `references/model_configs/generation_config.json`

- Source: local copy of `Qwen3.5-27B-FP8`
- Purpose: record the default decoding parameters that affected the evaluation

## Licensing Boundary

The repository-level [LICENSE](LICENSE) applies to original material created for this evaluation bundle, including:

- repository README files
- protocol and summary documents under `docs/`
- environment snapshot under `environment/`
- script snapshots under `scripts_snapshot/`
- generated raw result files under `raw_results/`

Third-party files under `references/` remain subject to their upstream terms.

If you plan to redistribute this bundle outside GitHub, or reuse the copied model configuration files independently, you should verify the applicable upstream terms from the original model providers.
