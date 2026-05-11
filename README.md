# Ascend NPU 算子融合研究

> Triton-Ascend + torch_npu 内置 fused op 路径在 LLM 推理上的算子融合实验记录与代码。

围绕 Ascend 910B4 + CANN 8.5.1 + Triton-Ascend 3.2.0 的 LLM 推理算子融合空间，做了两轮完整实验，沉淀出可跨实验复用的方法论。两份完整实验报告 + Triton kernel 源码 + benchmark / profile 脚本全部在本仓库。

## 实验摘要

### Case 1 · Qwen3.5 基础算子融合（kernel 级）

详见 [`qwen3.5_fusion_report.md`](./qwen3.5_fusion_report.md)。

| 算子融合 | shape (fp16) | Triton vs torch_npu |
|---|---|---|
| RMSNorm（5 aten → 1 kernel） | 4096×4096 | **3.14×** |
| **add + RMSNorm（6 aten → 1 kernel）** | **4096×4096** | **4.32×** |
| SwiGLU `silu(gate)·up` | 4096×12288 | **1.60×** |
| Multi-row RMSNorm（修小 N 启动坑） | 8192×128 | **1.38×**（naive 反慢 0.37×） |

端到端 Amdahl ceiling 在 RMSNorm/SwiGLU 占比下约 **3-5%**。

### Case 2 · Mamba-2 2.7B 端到端融合（架构级）

详见 [`mamba2_fusion_report.md`](./mamba2_fusion_report.md)。

| 指标 | baseline | fused | 提升 |
|---|---:|---:|---:|
| Decode tok/s @ gen_len=64 | 5.10 | **10.23** | **2.00×** |
| Prefill ms @ prompt_len=512 | 2444 | **333** | **7.34×** |
| Prefill tok/s @ prompt_len=4096 | OOM | 1949 | – |
| HBM peak @ prompt_len=4096 | OOM (≥20 GiB) | 8.47 GB | **~5× 上限** |
| 文本一致性 | – | 字符级完全一致 | – |
| transformers 源码修改 | – | **0 行**（全 monkey-patch） | – |

## 跨实验沉淀的方法论

1. **NPU 不是 dispatch-bound** —— `torch.compile` / `NPUGraph` / `torchair` 三后端对单卡 decode 都是 0~负收益，与 CUDA 优化 playbook 完全相反
2. **einsum 是被低估的原语** —— NPU 自动识别为 BatchMatMul 走 cube core，比手工 `unsqueeze.expand.sum` 快几倍且 HBM 低数量级
3. **先扫 `dir(torch_npu)` 找内置 fused op，再写 Triton** —— `npu_rms_norm` 一行 +18%，自写 Triton SSM kernel 才 +1% 绝对值
4. **Triton-Ascend grid sizing 关键** —— 910B4 24 个 AICore，grid program 数应在低百量级；per-program 内部工作 < ~1000 浮点运算就要合并多行多通道
5. **NPU 单 kernel launch ~280us 是物理下限** —— 再要往下走必须做跨层合并或 batch decode

## 文件结构

```
qwen3.5_fusion_report.md     # Case 1 完整报告
mamba2_fusion_report.md      # Case 2 完整报告
npu_mamba2_patches.py        # Mamba-2 主 monkey-patch 模块（apply / revert / is_applied）
triton_ssm_kernel.py         # Mamba-2 SSM decode kernel（Triton-Ascend）
triton_conv_kernel.py        # Mamba-2 conv1d decode kernel（channel-blocked v2）
triton_smoke.py              # Triton-Ascend smoke test
bench_baseline.py            # baseline 单测
bench_ab.py                  # A/B 对比 bench
bench_long_prompt.py         # 长 prompt fused-only bench
bench_swiglu_alts.py         # SwiGLU 三种实现 micro-bench
bench_conv1d_alts.py         # conv1d 三种实现 micro-bench
profile_baseline.py          # baseline profile 跑批
profile_fused.py             # fused profile 跑批
analyze_profile.py           # CSV → top-N op 表的工具
test_*.py                    # SSM / conv / segment_sum / npu_rms_norm 数值正确性 + NPU graph 探索
```

## 复现要求

- Ascend 910B4（其它 910/310 系列未测试）
- CANN ≥ 8.5.1
- torch 2.9.0 + torch_npu 2.9.0.post1
- triton-ascend 3.2.0
- transformers 4.57.6

## 注意

- 本仓库为研究记录与代码，不构成生产级推理加速库；所有 patch 通过 monkey-patch 注入，不修改任何上游源码
- Qwen3.5 模型源码（`modeling_qwen3_5.py`）作为分析对象本地保留，**未推入本仓库**（版权归 Qwen / transformers）
- 内部测试节点路径与具体 IP 已脱敏；复现时按本地环境替换
