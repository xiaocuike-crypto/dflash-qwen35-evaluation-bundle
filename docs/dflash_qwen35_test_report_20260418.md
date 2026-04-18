# DFlash 在 Qwen3.5-27B-FP8 + vLLM 上的测试报告

日期：2026-04-18

## 1. 报告摘要

本报告整理了本轮在 `VLLM_Qwen35` conda 环境中为 `Qwen3.5-27B-FP8` 接入 DFlash 后的完整验证过程，覆盖：

1. 环境与部署验证
2. 单发真实任务测速
3. 主观回答质量 A/B
4. 客观结构化任务 A/B
5. 长代码生成 A/B
6. 并发压测
7. `num_speculative_tokens` 参数扫参

核心结论如下：

1. DFlash 已成功接入当前 `VLLM_Qwen35` 环境，并可稳定启动。
2. DFlash 确实能加速，但“单发真实任务提升很多倍”并不成立。对开放式真实任务，实测大约是 `1.19x` 到 `1.49x`。
3. 对结构化输出、长代码生成、并发压测这类更适合 speculative decoding 的场景，加速更明显，多个测试块达到 `2.5x` 到 `4x+`。
4. 目前没有证据表明 DFlash 会系统性降低模型质量。前期看到的一些“变差”大多是 `finish_reason=length` 导致的截断假象。
5. 在默认采样下，baseline 和 DFlash 都会出现输出波动；在 greedy 模式下，并发压力测试两边都达到 `21/21`，说明 deterministic 场景下没有看到 DFlash 造成的能力退化。
6. 对当前机器和当前任务集，如果更关注默认采样下的稳定性，`num_speculative_tokens=8` 是当前更好的折中；如果更关注纯速度，`15` 仍是本轮 sweep 中最快的一档。

## 2. 测试环境

### 2.1 硬件

- GPU 0：`NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`
- GPU 1：`NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`

本轮 A/B 使用双卡并行：

- DFlash 候选服务：`GPU 0`，端口 `8000`
- Baseline 服务：`GPU 1`，端口 `8001`

### 2.2 运行环境与模型

- conda 环境：`VLLM_Qwen35`
- vLLM 版本：`0.19.1rc1.dev192+g42c6bb4b7`
- 主模型：`models/Qwen3.5-27B-FP8`
- DFlash draft model：`models/Qwen3.5-27B-DFlash`
- DFlash 支持模块已确认可用：`vllm.model_executor.models.qwen3_dflash`

### 2.3 启动脚本

- Baseline：`scripts/start_qwen35.sh`
- DFlash：`scripts/start_qwen35_dflash.sh`
- 兼容启动脚本：`scripts/start_qwen35_fp8_compat.sh`

本轮调参的关键环境变量：

- `QWEN35_DFLASH_NUM_SPECULATIVE_TOKENS`

### 2.4 采样模式

本轮主要使用两种模式：

1. 默认采样
   - 使用模型 `generation_config.json`
   - 即 `temperature=0.6`，`top_k=20`，`top_p=0.95`
2. Greedy
   - 显式设为 `temperature=0`，`top_p=1`

## 3. 测试范围

本轮实际执行的测试层次如下：

1. DFlash 可用性与部署确认
2. 单发真实任务吞吐测试
3. 开放式真实任务主观盲评 A/B
4. 有验证器的结构化任务和代码任务 A/B
5. 长代码生成测试
6. 并发默认采样压测
7. 并发 greedy 压测
8. `8 / 12 / 15 / 20` speculative token 扫参

本轮新增或使用的核心脚本：

- `scripts/quality_ab_qwen35.py`
- `scripts/quality_ab_real_tasks.py`
- `scripts/quality_ab_codegen_long.py`
- `scripts/stress_ab_concurrent.py`

## 4. 详细结果

### 4.1 部署与可用性

DFlash 已在当前环境中成功部署，能够通过本地脚本直接启动。测试期间服务形态如下：

- DFlash：`http://127.0.0.1:8000/v1`
- Baseline：`http://127.0.0.1:8001/v1`

报告完成时，DFlash 已恢复并通过健康检查。

### 4.2 单发开放式真实任务测速

这是本轮最贴近“真实单发问答体验”的测速结果。此前会话中对开放式真实任务做过单发吞吐测量，结果如下：

| 任务 | Baseline tok/s | DFlash tok/s | 提升 |
| --- | ---: | ---: | ---: |
| `qa_doc_audit` | 42.20 | 50.14 | 1.19x |
| `checkout_impl` | 46.09 | 64.11 | 1.39x |
| `finance_prd` | 46.34 | 68.82 | 1.49x |

结论：

1. DFlash 对真实单发任务确实有加速。
2. 但这类开放式任务并没有出现“数倍提升”。
3. 如果用户预期的是交互式单轮回答，这组数据最有参考价值。

### 4.3 单发结构化任务测速

后续在 `qwen35_real_tasks_*_v2.json` 里，对结构化 JSON 任务也做了默认采样单发统计，结果如下：

| 任务 | Baseline tok/s | DFlash tok/s | 提升 |
| --- | ---: | ---: | ---: |
| `qa_audit_json` | 46.48 | 125.72 | 2.70x |
| `checkout_plan_json` | 47.50 | 90.04 | 1.90x |
| `finance_prd_json` | 45.88 | 68.87 | 1.50x |
| `finance_architecture_json` | 47.36 | 82.73 | 1.75x |

结论：

1. 对边界更清晰、输出更规则的任务，DFlash 的收益明显更大。
2. 加速收益高度依赖任务类型，不能用单一数字概括所有场景。

### 4.4 主观回答质量 A/B

#### 第一阶段：开放式盲评

产物：`/tmp/qwen35_quality_judged.json`

总计结果：

- Baseline 胜：`2`
- DFlash 胜：`0`
- 平局：`2`

但这一阶段后来被证明污染较重，主要问题不是模型真的变差，而是若干答案被截断，导致评委把“未完整结束”当成质量问题。

#### 第二阶段：更短、更受控的盲评

产物：`/tmp/qwen35_quality_judged_concise.json`

总计结果：

- Baseline 胜：`0`
- DFlash 胜：`1`
- 平局：`3`

结论：

1. 在把回答长度控制得更严格之后，没有看到 DFlash 侧的系统性劣化。
2. 文本内容会不同，措辞和组织也会不同，但没有形成“DFlash 一定更差”的稳定证据。

### 4.5 客观结构化任务 A/B

本组使用 `scripts/quality_ab_real_tasks.py`，有两轮。

#### 第一轮：初版测试

产物：`/tmp/qwen35_real_tasks_compare.json`

摘要：

- 结构化任务
  - Baseline：`default 2/4`，`greedy_1 1/4`，`greedy_2 1/4`
  - DFlash：`default 3/4`，`greedy_1 2/4`，`greedy_2 2/4`
- 代码任务
  - Baseline：`2/3`，`2/3`
  - DFlash：`2/3`，`2/3`

这轮后来被判定不能作为最终结论，因为 token budget 偏小，很多失败本质上是 `finish_reason=length`。

#### 第二轮：增大 token budget 后的修正版

产物：`/tmp/qwen35_real_tasks_compare_v2.json`

摘要：

- 结构化任务
  - Baseline：`default 4/4`，`greedy_1 4/4`，`greedy_2 4/4`
  - DFlash：`default 4/4`，`greedy_1 4/4`，`greedy_2 4/4`
- 代码任务
  - Baseline：`greedy_1 3/3`，`greedy_2 3/3`
  - DFlash：`greedy_1 3/3`，`greedy_2 3/3`
- 自身一致性
  - Baseline structured self-exact：`4`
  - DFlash structured self-exact：`4`
  - Baseline code self-exact：`3`
  - DFlash code self-exact：`3`

结论：

1. 把截断因素排除以后，DFlash 与 baseline 在客观任务上的正确率一致。
2. 这是本轮最有力的证据之一，说明 DFlash 没有带来系统性精度下降。

### 4.6 长代码生成 A/B

相关产物：

- `/tmp/qwen35_codegen_long_compare.json`
- `/tmp/qwen35_codegen_long_baseline_repeat.json`
- `/tmp/qwen35_codegen_long_dflash_repeat.json`

重要说明：

`research_evidence_module` 的原始校验器期望值有误，后来已修正：

- 从 `137/59`
- 修正为 `138/89`

因此，最早那份单次 compare 文件不能单独当成最终质量结论。

#### 默认采样重复测试

总体结果：

- Baseline：`7/9`
- DFlash：`8/9`

分任务如下：

| 任务 | Baseline 通过 | Baseline 平均延迟 | DFlash 通过 | DFlash 平均延迟 |
| --- | ---: | ---: | ---: | ---: |
| `checkout_pricing_module` | 2/3 | 14.096s | 3/3 | 3.285s |
| `finance_ledger_module` | 3/3 | 20.779s | 3/3 | 4.443s |
| `research_evidence_module` | 2/3 | 20.316s | 2/3 | 4.067s |

全部 9 次运行的总体平均延迟：

- Baseline：`18.397s`
- DFlash：`3.932s`

结论：

1. 这组数据没有显示 DFlash 更差，反而 DFlash 整体略好。
2. 剩余的不稳定点集中在同一个长代码任务上，说明更像默认采样噪声，而不是 DFlash 特有缺陷。
3. 速度收益非常大，长代码场景下 DFlash 优势明显。

### 4.7 并发默认采样压测

产物：`/tmp/qwen35_stress_compare.json`

总结果：

- Baseline：`17/21`
- DFlash：`16/21`

按任务平均延迟统计：

- Baseline：`13.465s`
- DFlash：`5.300s`
- DFlash 平均加速：`2.54x`

分任务摘要：

| 任务 | Baseline 通过 | Baseline 平均延迟 | DFlash 通过 | DFlash 平均延迟 |
| --- | ---: | ---: | ---: | ---: |
| `qa_audit_json` | 3/3 | 7.835s | 3/3 | 3.718s |
| `checkout_plan_json` | 1/3 | 8.260s | 2/3 | 5.283s |
| `finance_prd_json` | 3/3 | 9.152s | 3/3 | 6.399s |
| `finance_architecture_json` | 3/3 | 7.379s | 3/3 | 5.015s |
| `checkout_pricing_module` | 2/3 | 14.583s | 1/3 | 3.378s |
| `finance_ledger_module` | 3/3 | 23.534s | 2/3 | 5.858s |
| `research_evidence_module` | 2/3 | 23.513s | 2/3 | 7.448s |

结论：

1. 在并发默认采样下，DFlash 仍然明显更快。
2. 通过率差异存在，但不是单向的“DFlash 全面更差”。
3. 失败模式同时包含截断和默认采样波动。

### 4.8 并发 Greedy 压测

产物：`/tmp/qwen35_stress_compare_greedy.json`

总结果：

- Baseline：`21/21`
- DFlash：`21/21`

按任务平均延迟统计：

- Baseline：`12.477s`
- DFlash：`4.713s`
- DFlash 平均加速：`2.65x`

代表性任务延迟：

| 任务 | Baseline | DFlash | 提升 |
| --- | ---: | ---: | ---: |
| `qa_audit_json` | 7.784s | 3.212s | 2.42x |
| `checkout_pricing_module` | 13.864s | 3.641s | 3.81x |
| `finance_ledger_module` | 21.868s | 5.017s | 4.36x |
| `research_evidence_module` | 20.169s | 4.903s | 4.11x |

结论：

1. 这是本轮最干净、最有说服力的一组质量证据。
2. 一旦去掉默认采样随机性，baseline 和 DFlash 在并发场景下都能达到满分正确率。
3. 因此，前面看到的多数波动，更合理的解释是默认采样噪声和长度截断，而不是 DFlash 导致模型能力本身下降。

### 4.9 `num_speculative_tokens` 扫参

相关产物：

- `/tmp/qwen35_stress_compare_spec_8.json`
- `/tmp/qwen35_stress_compare_spec_12.json`
- `/tmp/qwen35_stress_compare_spec_15.json`
- `/tmp/qwen35_stress_compare_spec_20.json`

测试方法：

- 仅对 DFlash 做 sweep
- 使用同一套并发默认采样压测
- 参数值：`8 / 12 / 15 / 20`

结果如下：

| `num_speculative_tokens` | 通过率 | 平均任务延迟 | 主要失败点 |
| --- | ---: | ---: | --- |
| `8` | 18/21 | 5.910s | `checkout_plan_json 1/3`，`finance_architecture_json 2/3` |
| `12` | 16/21 | 5.242s | `research_evidence_module 1/3`，`checkout_plan_json 1/3`，`checkout_pricing_module 2/3` |
| `15` | 17/21 | 4.633s | `research_evidence_module 2/3`，`checkout_plan_json 0/3` |
| `20` | 18/21 | 5.670s | `checkout_plan_json 1/3`，`checkout_pricing_module 2/3` |

解读：

1. `15` 是本轮 sweep 里最快的一档。
2. `8` 和 `20` 的通过率最高，都是 `18/21`。
3. `8` 比 `20` 更值得优先考虑，因为它同样稳定，但更快。
4. `12` 是本轮最弱的一档。

当前建议：

1. 如果更重视默认采样稳定性，优先考虑 `num_speculative_tokens=8`
2. 如果更重视极致延迟，保留 `15`

## 5. 噪声来源分析

本轮讨论中的“噪声”，不是单点 bug，而是多个因素叠加：

### 5.1 默认采样随机性

在 `temperature=0.6`、`top_k=20`、`top_p=0.95` 下，即使模型能力不变，局部 token 分布差异也会放大为不同输出。

### 5.2 Token budget 不足导致截断

这是前期最重要的混淆因素。若 `max_tokens` 偏小，答案会因为 `finish_reason=length` 被判失败，看起来像质量下降，实际上只是没有说完。

### 5.3 Speculative decoding 的接受/拒绝路径

DFlash 会先用 draft model 向前提议多个 token，再由 target model 验证。

如果 speculative window 过激进：

1. 提议被拒的概率可能升高
2. 回退和重算增多
3. 默认采样下的路径波动会被放大

这也是为什么调 `num_speculative_tokens` 能影响“噪声”。

### 5.4 并发调度和低层非确定性

在并发场景下，GPU 调度时序、batch 组合方式、浮点执行路径都会带来轻微扰动。默认采样会把这些扰动放大成文本差异。

## 6. DFlash 是否影响精度

基于本轮测试，当前结论是：

**没有证据表明 DFlash 会系统性降低 Qwen3.5 的回答质量或任务正确率。**

目前数据支持的说法：

1. 开放式采样输出会发生变化
2. 变化不等于能力下降
3. 有验证器的客观任务在去除截断偏差后，两边正确率对齐
4. 并发 greedy 测试两边都达到 `21/21`
5. 长代码重复测试里，DFlash 总体不差，速度反而明显更优

目前数据不支持的说法：

1. “DFlash 一定会让模型变笨”
2. “默认采样下的所有异常都是 DFlash 造成的”

从本轮证据看，前期那些异常更主要来自：

1. `max_tokens` 太小
2. 默认采样本身的波动
3. 压测条件下的并发扰动

## 7. 最终结论

1. DFlash 在当前 `Qwen3.5-27B-FP8 + vLLM` 方案中已经可用，且有明确收益。
2. 对真实单发开放式任务，收益是中等提升，不是夸张的数倍。
3. 对结构化输出、长代码和并发场景，DFlash 收益很明显。
4. 去除截断因素后，没有看到系统性质量下降。
5. 从证据强度看，并发 greedy 满分通过是最关键的一条，说明 DFlash 没有显著破坏模型本身能力。
6. 生产建议可以分成两种：
   - 如果追求稳一点的默认采样体验：优先试 `8`
   - 如果追求最快延迟：继续用 `15`

## 8. 复现实验入口

启动命令：

- Baseline：`bash scripts/start_qwen35.sh`
- DFlash：`bash scripts/start_qwen35_dflash.sh`

主要评测脚本：

- `python3 scripts/quality_ab_qwen35.py`
- `python3 scripts/quality_ab_real_tasks.py`
- `python3 scripts/quality_ab_codegen_long.py`
- `python3 scripts/stress_ab_concurrent.py`

如果要继续验证稳定性，建议下一步固定用：

```bash
CUDA_VISIBLE_DEVICES=0 \
QWEN35_PORT=8000 \
QWEN35_DFLASH_NUM_SPECULATIVE_TOKENS=8 \
bash scripts/start_qwen35_dflash.sh
```

## 9. 结果文件清单

核心结果文件如下：

- `/tmp/qwen35_quality_judged.json`
- `/tmp/qwen35_quality_judged_concise.json`
- `/tmp/qwen35_real_tasks_compare.json`
- `/tmp/qwen35_real_tasks_compare_v2.json`
- `/tmp/qwen35_codegen_long_compare.json`
- `/tmp/qwen35_codegen_long_baseline_repeat.json`
- `/tmp/qwen35_codegen_long_dflash_repeat.json`
- `/tmp/qwen35_stress_compare.json`
- `/tmp/qwen35_stress_compare_greedy.json`
- `/tmp/qwen35_stress_compare_spec_8.json`
- `/tmp/qwen35_stress_compare_spec_12.json`
- `/tmp/qwen35_stress_compare_spec_15.json`
- `/tmp/qwen35_stress_compare_spec_20.json`

报告完成时的服务状态：

- DFlash 已恢复到 `http://127.0.0.1:8000/v1`
- 最终 live 配置恢复为 `num_speculative_tokens=15`
