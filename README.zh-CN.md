# DFlash on Qwen3.5-27B-FP8 Evaluation Bundle

日期：2026-04-18

本目录用于归档本轮 `Qwen3.5-27B-FP8 + vLLM + DFlash` 的评测材料，方便后续整理为开源项目评测说明、技术博客或复现实验说明。

## 1. 结论摘要

截至 2026-04-18，本轮评测可以得出以下结论：

1. DFlash 已成功接入当前 `VLLM_Qwen35` 环境，并且使用的是 Qwen3.5 专用 drafter：
   - 本地模型目录：`models/Qwen3.5-27B-DFlash`
   - 对应上游项目：`z-lab/Qwen3.5-27B-DFlash`
2. DFlash 对速度确实有帮助，但收益强依赖任务类型。
   - 单发开放式真实任务，实测大致是 `1.19x ~ 1.49x`
   - 边界更明确的结构化任务、长代码和并发场景，速度收益更明显
3. 早期宽松测试下，DFlash 没有显示出系统性的客观正确率下降。
4. 但在更严格的“质量优先”双卡交叉协议下，当前已完整测过的 `spec=6 / 8 / 15` 都没有通过最终门槛。
5. 当前最接近通过的是 `spec=8`，其主要阻塞项不是结构化任务，也不是 greedy 并发，而是默认采样下的长代码稳定性。
6. 因此，DFlash 目前还不适合作为“生产默认路径”直接切换上线；更适合先用于 shadow、canary、可回退链路，或继续做 long-code-only 调参。

最终建议：

- 如果目标是“质量优先，速度第二”，当前结论是：`暂不建议将 DFlash 设为默认生产路径`
- 如果目标是“继续探索最优候选”，当前最值得继续深挖的是：`spec=8 + 长代码专用解码参数扫参`

## 2. 阅读顺序

建议按以下顺序阅读本目录：

1. 本文件 `README.zh-CN.md`
2. `environment/ENVIRONMENT.md`
3. `docs/quality_first_test_protocol_20260418.md`
4. `raw_results/qfirst_spec8_full_report.md`
5. `docs/dflash_spec_tokens_curve_20260418.md`
6. `docs/dflash_qwen35_test_report_20260418.md`

其中：

- `quality_first_test_protocol_20260418.md` 说明为什么后期结论比早期宽松结论更严格、更可信
- `qfirst_spec8_full_report.md` 是当前最值得外部读者先看的候选报告，因为 `spec=8` 是最接近通过质量门槛的一组
- `dflash_qwen35_test_report_20260418.md` 记录了从接入、测速到早期 A/B 的完整过程

## 3. 目录结构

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

说明：

- `docs/`
  - 归档人工整理后的报告、协议与曲线说明
  - 当前共 `3` 个文件
- `environment/`
  - 归档本次评测所使用的环境快照
- `raw_results/`
  - 归档 `/tmp` 中的原始结果、JSON、Markdown 报告和部分日志
  - 当前包含 `140` 个原始结果文件，另附 `1` 个阅读说明文件
- `references/`
  - 归档与模型/上游项目直接相关的配置与说明
  - 当前共 `4` 个文件
- `scripts_snapshot/`
  - 归档本轮测试使用过的关键脚本快照
  - 当前共 `12` 个文件

## 4. 最重要的报告文件

### 4.1 宽范围过程报告

- `docs/dflash_qwen35_test_report_20260418.md`

用途：

- 查看从 DFlash 接入到多轮测速、盲评、结构化任务、长代码和并发压测的完整过程

### 4.2 speculative token 曲线总结

- `docs/dflash_spec_tokens_curve_20260418.md`

用途：

- 查看 `num_speculative_tokens` 在 `4 / 6 / 8 / 12 / 15 / 16 / 20 / 24` 下的通过率与延迟曲线
- 当前曲线结论是：
  - 稳定性甜点更接近 `6~8`
  - 纯速度甜点更接近 `15`

### 4.3 质量优先协议

- `docs/quality_first_test_protocol_20260418.md`

用途：

- 说明为什么后续必须引入双卡交叉、方差控制和质量门槛

### 4.4 完整交叉 A/B 报告

核心文件：

- `raw_results/qfirst_spec6_full_report.md`
- `raw_results/qfirst_spec8_full_report.md`
- `raw_results/qfirst_spec15_full_report.md`

这三份报告是当前“最终生产判断”最重要的依据。

## 5. 当前最终判断

### 5.1 速度

在本轮环境下，DFlash 的速度收益是真实存在的，但不是单一倍数：

- 单发开放式真实任务：约 `1.19x ~ 1.49x`
- 更规则的结构化任务：收益往往更大
- 并发场景和长代码场景：收益也常明显高于开放式单发任务

### 5.2 质量

从宽松测试到严格测试，结论有一个明显演进：

1. 早期阶段：
   - 没看到明显“系统性精度下降”
   - 很多疑似质量退化，后面证明主要是 `finish_reason=length` 截断造成
2. 严格阶段：
   - 引入双卡方差控制
   - 引入交叉 A/B
   - 引入 hard gate / soft gate
   - 结果显示 `spec=6 / 8 / 15` 都未通过当前质量优先门槛

当前真正的稳定阻塞项是：

- `long-code repeat`

集中体现在以下任务类型：

- `checkout_pricing_module`
- `finance_ledger_module`
- `research_evidence_module`

这些任务对应的真实场景通常是：

- 业务规则密集的模块生成
- 状态型类/服务实现
- 清洗、去重、打分、聚合等较长函数或模块生成

## 6. 为什么“不是简单的参数配错”

本轮测试中，baseline 与 DFlash 并不是用两套完全不同的主模型采样参数在比。

关键事实：

1. 两边使用的是同一主模型：`Qwen3.5-27B-FP8`
2. 两边走的是同一套主启动链路，只是 DFlash 多了 speculative decoding 配置
3. 默认采样时，很多测试没有手工显式传 `temperature/top_p/top_k`，而是继承模型自身 `generation_config.json`
4. 当前本地主模型的默认采样是：
   - `temperature=0.6`
   - `top_k=20`
   - `top_p=0.95`
5. 当前运行模式是 `enable_thinking=false`

因此，当前长代码上的差距，不能直接解释成“baseline 用了好参数、DFlash 用了坏参数”。更合理的表述是：

- `DFlash 在默认采样下对长代码更敏感`
- `采样参数可能放大了波动，但还不能把差距完全归因于参数设置`

## 7. 当前最值得复测的方向

如果要继续推进，而不是直接停止，优先建议：

1. 以 `spec=8` 为主候选
2. 只做 `long-code-only` 的解码扫参
3. 专门对比以下解码设置：
   - `temperature=0, top_p=1.0`
   - `temperature=0.2, top_p=0.9`
   - `temperature=0.4, top_p=0.95`
   - `temperature=0.6, top_p=0.95`
4. 判断标准仍然沿用“质量优先、速度第二”

原因：

- `spec=8` 是当前最接近通过质量门槛的配置
- 如果长代码稳定性问题能通过解码参数压下去，DFlash 才有机会重新进入生产候选

## 8. 复现实验的建议入口

本目录已经保存了脚本快照，但这些脚本本质上是“归档快照”，默认仍假设原项目目录结构存在。

建议复现方式：

1. 保持原仓库目录结构
2. 使用原始路径下的 `scripts/start_qwen35.sh` 与 `scripts/start_qwen35_dflash.sh`
3. 参考本目录 `scripts_snapshot/` 中的脚本内容确认本轮评测时的实现版本
4. 使用 `raw_results/` 中的同名结果文件做对照

如果要按本轮协议直接复跑，优先参考：

- `scripts_snapshot/quality_first_crossover.py`
- `scripts_snapshot/quality_ab_real_tasks.py`
- `scripts_snapshot/quality_ab_codegen_long.py`
- `scripts_snapshot/stress_ab_concurrent.py`

## 9. 上游与本地引用关系

本轮使用的 DFlash drafter 不是泛化占位模型，而是 Qwen3.5 专用 drafter：

- 上游说明：`references/upstream/README.md`
- 本地 drafter 配置：`references/upstream/config.json`
- 主模型默认采样：`references/model_configs/generation_config.json`
- 主模型配置：`references/model_configs/config.json`

## 10. 对外发布时的建议表述

如果你要把这套材料整理成开源项目评测说明，建议对外表述保持下面这个边界：

1. DFlash 在本环境下已经成功跑通
2. DFlash 的速度提升真实存在
3. 但不同任务类型的收益差异很大
4. 宽松测试下没有看到明显系统性客观精度下降
5. 严格质量优先协议下，当前 `spec=6 / 8 / 15` 仍未达到生产默认切换标准
6. 当前最接近可用的是 `spec=8`，但还需要专门解决长代码默认采样稳定性

不建议直接对外写成：

- “DFlash 已经可以无损替代 baseline”
- “DFlash 在所有场景都能提升数倍”
- “当前参数已经是生产最优参数”

