# Raw Results Guide

本目录保存的是本轮 DFlash 评测的原始结果文件，主要来自 `/tmp`。文件数量较多，建议按命名规则阅读。

## 1. `qfirst_spec*_full_*`

这是最重要的一组文件，对应“质量优先双卡交叉协议”。

重点先看：

- `qfirst_spec6_full_report.md`
- `qfirst_spec8_full_report.md`
- `qfirst_spec15_full_report.md`

再根据需要查看：

- `*_report.json`
- `*_phase_a_*`
- `*_phase_b_*`
- `*_baseline_gpu*_stress_greedy.json`
- `*_candidate_gpu*_stress_greedy.json`
- `*.log`

含义：

- `phase_a`
  - candidate 在 GPU0
  - baseline 在 GPU1
- `phase_b`
  - candidate 在 GPU1
  - baseline 在 GPU0

## 2. `qwen35_stress_*`

这是并发压力测试结果。

常见文件：

- `qwen35_stress_baseline.json`
- `qwen35_stress_dflash.json`
- `qwen35_stress_compare.json`
- `qwen35_stress_baseline_greedy.json`
- `qwen35_stress_dflash_greedy.json`
- `qwen35_stress_compare_greedy.json`

如果文件名里带 `spec_4 / spec_6 / spec_8 / ...`，表示这是 speculative token sweep 的结果。

## 3. `qwen35_real_tasks_*`

这是客观结构化任务和短代码任务的 A/B 结果。

重点关注：

- `qwen35_real_tasks_compare.json`
- `qwen35_real_tasks_compare_v2.json`

说明：

- `v2` 是修正过 token budget 后的版本
- `v2` 比初版更适合作为客观结论依据

## 4. `qwen35_codegen_long_*`

这是长代码生成相关结果。

重点关注：

- `qwen35_codegen_long_compare.json`
- `qwen35_codegen_long_baseline_repeat.json`
- `qwen35_codegen_long_dflash_repeat.json`

这组文件对解释“为什么 DFlash 当前还不能作为默认生产路径”非常关键，因为主要阻塞项集中在这里。

## 5. `qwen35_*quality*` 与 `qwen35_quality_judged*`

这是开放式主观盲评结果。

常见文件：

- `qwen35_baseline_quality.json`
- `qwen35_dflash_quality.json`
- `qwen35_quality_judged.json`
- `qwen35_baseline_quality_concise.json`
- `qwen35_dflash_quality_concise.json`
- `qwen35_quality_judged_concise.json`

说明：

- 初版主观盲评受截断影响较大
- concise 版本更适合用于“宽松主观判断”的参考
- 这组文件不应单独替代质量优先协议结论

## 6. 建议阅读策略

如果时间有限，建议只看下面这些文件：

1. `qfirst_spec8_full_report.md`
2. `qfirst_spec6_full_report.md`
3. `qfirst_spec15_full_report.md`
4. `qwen35_real_tasks_compare_v2.json`
5. `qwen35_codegen_long_baseline_repeat.json`
6. `qwen35_codegen_long_dflash_repeat.json`
7. `qwen35_stress_compare_spec_6.json`
8. `qwen35_stress_compare_spec_8.json`
9. `qwen35_stress_compare_spec_15.json`

