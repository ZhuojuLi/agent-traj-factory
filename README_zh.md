# Agent Trajectory Factory（智能体长程多轮轨迹精炼工具库）

[![CI](https://github.com/ZhuojuLi/agent-traj-factory/actions/workflows/ci.yml/badge.svg)](https://github.com/ZhuojuLi/agent-traj-factory/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

面向长程多轮工具调用智能体后训练（SFT / RLVR）的模块化轨迹精炼、硬预算原子切窗与正确性门控加权工具库。

```mermaid
flowchart LR
  A["原始轨迹 JSONL"] --> B["1. 错误特征挖掘"] --> C["2. 回执校验与判分"] --> D["3. 原子事务切窗"] --> E["4. 零泄漏连通分量划分"] --> F["5. 门控 NLL 加权与 Sidecar"]
```

## 快速开始

```bash
pip install -e ".[torch,dev]" && CUDA_VISIBLE_DEVICES="" pytest --cov=trajfactory -q
python examples/gen_synthetic.py --output /tmp/traj_demo/raw_200.jsonl --count 200 --seed 42
trajfactory pipeline --input /tmp/traj_demo/raw_200.jsonl --out-dir /tmp/traj_demo/out --config config.example.yaml --nll-source placeholder
```

## 项目简介（What）

`agent-traj-factory`（命令行工具 `trajfactory`）将原始多轮 Agent 交互轨迹精炼为严格三字段（`{"uuid", "messages", "tools"}`）的 ChatML 训练数据，并生成独立正交的 Token 级权重与状态审计文件（Sidecar JSONL），保证训练行零污染与端到端哈希对齐。

## 设计动机（Why）

长程多轮 Agent 轨迹通常同时包含有价值的排错恢复步骤与工具执行报错、虚假成功声明（False-Green）、越界沙盒探测及超长前缀溢出。直接均匀监督会强化虚假完成声明和残缺工具事务，而朴素高 NLL 提权则会放大错误轮次的噪声梯度。`agent-traj-factory` 对未验证及错误风险片段严格锁定 `0.0` 权重，并在严格 `total_tokens <= window_tokens` 硬预算下实现有效监督 Token 100% 守恒。

## 核心架构

| 阶段 | 模块路径 | 核心不变量与工程保证 |
|---|---|---|
| 数据模式与导出 | `trajfactory.schema` | `Trajectory` / `Turn` / `ToolCall` / `ToolReceipt` 结构校验与严格三字段 `uuid/messages/tools` ChatML 导出 |
| 错误特征挖掘 | `trajfactory.mine` | YAML 规则库 + 流式多进程扫描（Python 异常栈、非零退出码、编辑未命中、管道掩盖测试失败、超时、重复死循环、沙盒套接字探测，自动区分只读噪声） |
| 回执校验与评测 | `trajfactory.judge` | 确定性虚假成功拦截器、零成本启发式规则（停滞编辑循环、失控超长推理、提前放弃、`t` 与 `t+1` 双轮探测污染）及支持 AB/BA 位置交换消偏的 `MockJudge` / `OpenAIHTTPJudge` |
| 原子事务切窗 | `trajfactory.window.atomic_window` | 严格执行 `total_tokens <= window_tokens` 硬预算且绝不拆分 `tool_call <-> tool_receipt`；按优先级装箱 `loss_mask=0` 前缀（固定任务头 -> 当前修改文件的历史依赖读取 -> 最近 `K` 个事务 -> 折叠早期历史，溢出自动淘汰） |
| 去重与数据集划分 | `trajfactory.window.dedup_split` | 剥离 `<environment_context>` / `<system-reminder>` 包装模板，解析 `instruction.md` 间接任务文件读取，按全局连通分量做分层划分，保证 Train/Val 任务哈希 0% 重叠 |
| 门控加权与损失函数 | `trajfactory.weight`, `trajfactory.train` | 六区域切片（`think`, `text`, `tool_name`, `exec_args`, `nl_summary`, `format`）、组内 OLS 长度残差校准（`NLL ~ log(tokens) + log(steps) + is_split`）、错误块锁定 `0.0` 与分片重归一化、正交 Sidecar 对账及数值稳定的 PyTorch `weighted_cross_entropy` |

## 实测验证结果

以下数据均在纯 CPU 环境（`CUDA_VISIBLE_DEVICES=""`）下由自动化测试集与 200 条合成多轮 SWE 轨迹（`--seed 42`，`config.example.yaml`，`window_tokens=4096`）端到端运行实测得出：

- **单元测试与属性测试**：**78 项测试全部通过**（含覆盖硬预算、零拆对与监督守恒的 Hypothesis 属性测试），代码行覆盖率 **96.57%**（`ruff check .` 零警告）。
- **错误挖掘（Stage 1）**：扫描 200 条合成轨迹，检出 **120** 条含异常特征轨迹（共 **405** 处活跃错误/探测命中，只读噪声误判为 **0**）。
- **回执与双轮污染门控（Stage 2）**：**25 / 25（100.0%）** 拦截虚假成功声明（`exit_code != 0` 或编辑 diff 为空）；**15 / 15（100.0%）** 检出沙盒探测双轮污染并同时标记 `turn t` 与 `turn t+1`；**135 / 200** 条轨迹通过综合过程判定。
- **原子切窗与 96 事务长程压测（Stage 3）**：200 条轨迹切分为 **230** 个原子窗口（**15** 条长程轨迹触发多窗切分，单窗最大 **3,950 <= 4,096** Token，事务对拆分率 **0**，监督 Token **57,020 -> 57,020（100.0% 守恒）**，折叠冗长输出 **45** 处，保留历史依赖读取 **15** 处，淘汰溢出前缀事务 **45** 个）；在 **96 事务 SWE 长程压测**（`25,377` Token）中生成 **13** 个均衡窗口，**最大窗口 `4,094 <= 4,096` Token（0 预算溢出）**，**5,040 / 5,040（100.0%）** 监督 Token 守恒。
- **零泄漏划分（Stage 4）**：230 个窗口归并为 **185** 个全局连通分量，划分为训练集 **203** 条（164 个独立任务）与验证集 **27** 条（21 个独立任务），**Train/Val 有效任务哈希重叠率为 0.0%**。
- **门控 NLL 加权与对账（Stage 5）**：训练集（**6,656** 个区域块，**20,916** 个纯净监督 Token，守恒误差 `4.00e-11 < 1e-6`）与验证集（**1,059** 个区域块，**3,104** 个纯净监督 Token，误差 `6.37e-12 < 1e-6`）均 100% 通过 UUID 与 SHA-256 Sidecar 一致性对账（`ok: true`）。

## 局限说明

- **离线哈希占位 NLL 与真实前向 NLL 区分**：离线 CPU 快速演示与合成数据默认通过确定性哈希占位符（`--nll-source placeholder`）生成 Token NLL 以支持零 GPU 复现；正式生产精炼需将参考/教师模型前向推理得到的真实子词级 Token NLL（`--nll-source precomputed`，经 `Turn.token_nlls`）传入 `weight/block_nll.py` 与 `weight/sidecar.py`。
- `config.example.yaml` 中的参数均为中性离线复现演示默认值，并非针对特定模型的生产超参。
- `MockJudge` 用于确定性离线回归验证；开放式语义判分需将 `OpenAIHTTPJudge` 指向实际推理接口。

## 开源许可

本项目基于 [MIT License](LICENSE) 开源。Copyright (c) 2026 Zhuoju Li。
