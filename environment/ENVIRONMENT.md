# Environment Snapshot

采集时间：`2026-04-18T15:34:39+08:00`

## 1. 系统

- OS: `Linux DESKTOP-6NOUDVK 6.6.87.2-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC Thu Jun 5 18:30:46 UTC 2025 x86_64 x86_64 x86_64 GNU/Linux`
- 工作目录：`/home/rq2/001Projects/3001MutiAgent/scripts`

## 2. GPU

通过 `nvidia-smi -L` 获取到的 GPU 信息：

- GPU 0: `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`
- GPU 1: `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`

说明：

- 更细粒度的 NVML 查询在当前 WSL/宿主权限条件下被系统阻断，因此本快照只保存了设备枚举结果

## 3. Python / 框架 / 环境

- conda 环境：`VLLM_Qwen35`
- Python: `3.12.13`
- vLLM: `0.19.1rc1.dev192+g42c6bb4b7`
- PyTorch: `2.11.0+cu130`
- Transformers: `4.57.6`

版本信息来自：

```bash
/home/rq2/miniconda3/envs/VLLM_Qwen35/bin/python -c \
"import sys, vllm, torch, transformers; \
print('python='+sys.version.split()[0]); \
print('vllm='+vllm.__version__); \
print('torch='+torch.__version__); \
print('transformers='+transformers.__version__)"
```

## 4. 模型

主模型：

- 路径：`/home/rq2/001Projects/3001MutiAgent/models/Qwen3.5-27B-FP8`
- served model name：`MiniMax-M2.5`

DFlash drafter：

- 路径：`/home/rq2/001Projects/3001MutiAgent/models/Qwen3.5-27B-DFlash`
- 上游来源：`z-lab/Qwen3.5-27B-DFlash`

相关配置快照见：

- `../references/model_configs/generation_config.json`
- `../references/model_configs/config.json`
- `../references/upstream/README.md`
- `../references/upstream/config.json`

## 5. 服务形态

本轮测试中主要使用以下两个本地服务：

- DFlash: `http://127.0.0.1:8000/v1`
- Baseline: `http://127.0.0.1:8001/v1`

健康检查在归档时通过：

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8001/health
```

## 6. 启动方式

归档时对应的关键脚本：

- `../scripts_snapshot/start_qwen35.sh`
- `../scripts_snapshot/start_qwen35_fp8_compat.sh`
- `../scripts_snapshot/start_qwen35_dflash.sh`

关键运行开关：

- `QWEN35_ENABLE_THINKING=false`
- `QWEN35_ENABLE_DFLASH=true|false`
- `QWEN35_DFLASH_NUM_SPECULATIVE_TOKENS=<N>`
- `QWEN35_PORT=8000|8001`
- `CUDA_VISIBLE_DEVICES=0|1`

## 7. 默认采样来源

本轮很多默认采样测试没有手工显式覆盖采样参数，而是继承主模型的 `generation_config.json`。

当前本地快照中，主模型默认采样为：

- `temperature=0.6`
- `top_k=20`
- `top_p=0.95`

greedy 测试中则显式使用：

- `temperature=0.0`
- `top_p=1.0`

## 8. 重要说明

本目录没有打包模型权重本体，只保存：

1. 环境信息
2. 配置快照
3. 启动脚本快照
4. 测试脚本快照
5. 原始结果与报告

如果要在别的机器上复现，需要自行准备：

- `Qwen3.5-27B-FP8`
- `Qwen3.5-27B-DFlash`
- 支持 Qwen3.5 与 DFlash 的 vLLM 环境

