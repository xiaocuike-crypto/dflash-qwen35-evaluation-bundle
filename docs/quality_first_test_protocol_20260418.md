# DFlash 质量优先测试协议

日期：2026-04-18

## 1. 目标

本协议用于在“质量优先、速度第二”的原则下，评估 DFlash 配置是否可以进入生产候选。

决策原则：

1. 先做质量非劣判断
2. 只有质量不过线的候选才被淘汰
3. 只有通过质量门槛的候选，才进入速度排序

## 2. 为什么必须做双卡交叉

即使两张 GPU 型号相同，也可能存在单体差异：

1. 平均延迟不同
2. p95 延迟不同
3. 极少数 deterministic 任务也可能出现单卡上的不稳定现象

因此本协议要求：

1. 先做同配置双卡方差测试
2. 再做交叉 A/B
   - Phase A：candidate 在 GPU0，baseline 在 GPU1
   - Phase B：candidate 在 GPU1，baseline 在 GPU0

这样才能把“GPU 差异”与“DFlash 差异”尽量拆开。

## 3. 测试层次

### 3.1 同配置 GPU 方差测试

目的：

- 量化 GPU0 与 GPU1 在相同配置下的延迟差异和稳定性差异

当前采用：

- `concurrent greedy stress`

理由：

- greedy 能去掉默认采样随机性
- 任务集覆盖结构化任务和代码任务
- 同时可以看质量与速度

输出指标：

- pass rate
- avg latency
- p50 latency
- p95 latency

### 3.2 客观结构化任务测试

脚本：

- `quality_ab_real_tasks.py`

目的：

- 检查结构化 JSON 与短代码任务的客观正确率
- 同时观察 default 与 greedy 表现

当前门槛：

- 候选配置总通过数不能低于 baseline

### 3.3 长代码重复测试

脚本：

- `quality_ab_codegen_long.py repeat-default`

目的：

- 检查较长代码输出在默认采样下的稳定性
- 观察功能错误是否增加

当前软门槛：

- 候选配置通过率不得比 baseline 低超过 `5` 个百分点

### 3.4 并发默认采样压测

脚本：

- `stress_ab_concurrent.py`

目的：

- 检查真实默认采样条件下的质量波动
- 检查截断率
- 检查并发下的延迟收益

当前软门槛：

- 候选通过率不得比 baseline 低超过 `10` 个百分点
- 候选截断数不得比 baseline 多 `2` 个以上

### 3.5 并发 Greedy 压测

脚本：

- `stress_ab_concurrent.py --greedy`

目的：

- 检查 deterministic 场景下是否仍有质量退化

当前硬门槛：

- 候选总通过数不得低于 baseline

理由：

- 如果 greedy 场景都退化，就不能再解释成“默认采样噪声”

## 4. 评价体系

### 4.1 硬门槛

候选必须同时满足：

1. `objective real tasks` 不劣于 baseline
2. `concurrent greedy stress` 不劣于 baseline

### 4.2 软门槛

候选还应尽量满足：

1. `long-code repeat` 不显著差于 baseline
2. `concurrent default stress` 不显著差于 baseline
3. `truncation` 不显著恶化

### 4.3 速度指标

只有在质量门槛通过后，才比较速度：

1. avg latency
2. p50 latency
3. p95 latency

当前尚未纳入但后续建议加入：

1. TTFT
2. completion tok/s
3. streaming token cadence

## 5. 当前实施步骤

本次执行步骤如下：

1. 对 baseline 做同配置双卡 greedy 方差测试
2. 对 DFlash candidate 做同配置双卡 greedy 方差测试
3. 执行 Phase A 交叉测试
   - candidate on GPU0
   - baseline on GPU1
4. 执行 Phase B 交叉测试
   - candidate on GPU1
   - baseline on GPU0
5. 汇总：
   - objective real tasks
   - long-code repeat
   - concurrent default stress
   - concurrent greedy stress
6. 按质量门槛给出 pass/fail 结论
7. 恢复线上服务

## 6. 当前脚本实现

自动化脚本：

- `quality_first_crossover.py`

当前能力：

1. 自动启停 baseline 与 DFlash 服务
2. 自动做双卡方差测试
3. 自动做交叉 A/B
4. 自动生成 JSON 报告
5. 自动生成 Markdown 报告
6. 自动恢复 live DFlash 服务

## 7. 当前结论使用方式

当前协议适合做：

1. 候选参数初筛
2. 质量优先决策
3. GPU 差异控制

当前协议还不够覆盖的部分：

1. 开放式真实任务的盲评复测
2. 更大样本量的生产回放集
3. TTFT 与 streaming 指标

因此，最终生产结论建议采用两阶段：

1. 阶段一：用本协议做客观质量筛选
2. 阶段二：对入围候选做真实生产 prompt 回放

## 8. 后续建议

基于当前已有结果，下一轮建议直接测：

- `spec=7`
- `spec=8`
- `spec=15`

并继续使用同一套协议，而不是再临时换规则。

原因：

1. `spec=6` 在小样本 sweep 里曾最好，但完整交叉测试未通过质量门槛
2. `spec=8` 是当前次优稳定点，值得用相同协议复核
3. `spec=15` 是当前速度最优点，需要确认它在质量优先体系下是否可接受
