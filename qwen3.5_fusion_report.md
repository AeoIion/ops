# Triton on Ascend 910B4：Qwen3.5 算子融合加速实验报告

**日期**：2026-04-21
**作者**：北京昇腾研发部

## 1. 实验背景

评估 Triton-Ascend 在 Qwen3.5 关键算子上相对 torch_npu 原生实现的加速效果，回答：

- 哪些算子值得 Triton 重写？
- 怎么写才真能跑赢 torch_npu 原生？
- 端到端推理能拿到多少加速？

## 2. 硬件与软件环境

| 项 | 值 |
|---|---|
| 机器 | 内部测试节点（aarch64 / Ubuntu 22.04） |
| NPU | Ascend 910B4 × 8（32 GB HBM/卡），测试使用 NPU 1 |
| 驱动 | 25.5.0 |
| CANN | 8.5.1（bisheng 编译器） |
| Python / PyTorch / torch_npu / triton-ascend | 3.11 / 2.9.0 / 2.9.0.post1 / 3.2.0 |
| 容器 | docker `ops`，`/data` 作为共享工作区 |

Benchmark 方法：warmup 20 + 迭代 100，`torch.npu.synchronize()` 夹持，取均值。speedup = `torch_ms / triton_ms`（>1 即 Triton 更快）。

## 3. Qwen3.5 算子候选

从 `modeling_qwen3_5.py` 扫出的高频算子：

| 算子 | 调用频次/层 | 融合潜力 |
|---|---|---|
| `Qwen3_5RMSNorm` | 4 次（input_ln + post_attn_ln + q_norm + k_norm） | ★★★ |
| `silu(gate)*up` (SwiGLU) | 1 次 | ★★ |
| `residual + x → RMSNorm` | 2 次 | ★★★★ |

重点验证 RMSNorm、SwiGLU、add+RMSNorm 三条路径。

## 4. 成功的方向

### 4.1 RMSNorm 融合（5 aten → 1 kernel）

torch 实现 `x * rsqrt(mean(x²)+eps) * (1+w)` 等效 5 个独立 aten op，每步都 HBM 往返。Triton kernel 合并到一次 launch。

```python
@triton.jit
def rmsnorm_kernel(x_ptr, w_ptr, out_ptr, N, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N); mask = cols < N
    x = tl.load(x_ptr + row*N + cols, mask=mask).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x*x, axis=0) / N + eps)
    w = tl.load(w_ptr + cols, mask=mask).to(tl.float32)
    tl.store(out_ptr + row*N + cols, (x * rstd) * (1.0 + w), mask=mask)
```

| shape | dtype | torch_ms | triton_ms | **speedup** |
|---|---|---|---|---|
| 4096×4096 | fp16 | 0.959 | 0.306 | **3.14×** |
| 4096×4096 | bf16 | 0.948 | 0.307 | **3.09×** |
| 2048×4096 | fp16 | 0.324 | 0.189 | 1.72× |

### 4.2 `add + RMSNorm` 融合（6 aten → 1 kernel）

Pre-norm 模式每层都出现的 `residual + attn_out → RMSNorm`，把 add 吞进 RMSNorm 入口一步完成。

```python
@triton.jit
def add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, out_ptr, N, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N); mask = cols < N
    x = tl.load(x_ptr + row*N + cols, mask=mask).to(tl.float32)
    r = tl.load(r_ptr + row*N + cols, mask=mask).to(tl.float32)
    s = x + r                               # ← 融合点
    rstd = 1.0 / tl.sqrt(tl.sum(s*s, axis=0) / N + eps)
    w = tl.load(w_ptr + cols, mask=mask).to(tl.float32)
    tl.store(out_ptr + row*N + cols, (s * rstd) * (1.0 + w), mask=mask)
```

| shape | dtype | torch_ms | triton_ms | **speedup** |
|---|---|---|---|---|
| 4096×4096 | fp16 | 1.331 | 0.308 | **4.32×** |
| 4096×4096 | bf16 | 1.340 | 0.310 | **4.32×** |

多融一个 add，收益从 3.14× 涨到 **4.32×**，佐证"融合越多越赚"。

### 4.3 SwiGLU `silu(gate)·up` 融合（2 aten → 1 kernel）

Qwen3.5 MLP 中段 `act_fn(gate_proj(x)) * up_proj(x)` 的尾部两步。

| shape | dtype | torch_ms | triton_ms | **speedup** |
|---|---|---|---|---|
| 4096×12288 | fp16 | 0.818 | 0.512 | **1.60×** |
| 4096×12288 | bf16 | 0.816 | 0.512 | 1.59× |
| 2048×12288 | fp16 | 0.384 | 0.263 | 1.46× |

### 4.4 multi-row RMSNorm（修小 N 的 grid 启动坑）

q_norm / k_norm 的 hidden=128，按 1 pid/row 启动 8192 个 program 会被 launch overhead 压垮（naive Triton 反慢 torch 一倍）。让每个 program 处理 `ROWS_PER_PROG` 行，grid 从 8192 降到几百。

```python
@triton.jit
def rmsnorm_multirow_kernel(x_ptr, w_ptr, out_ptr, M, N, eps,
                            ROWS_PER_PROG: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0); row_start = pid * ROWS_PER_PROG
    cols = tl.arange(0, BLOCK_N); col_mask = cols < N
    w = tl.load(w_ptr + cols, mask=col_mask).to(tl.float32)
    one_plus_w = 1.0 + w
    for i in tl.static_range(ROWS_PER_PROG):
        row = row_start + i
        if row < M:
            x = tl.load(x_ptr + row*N + cols, mask=col_mask).to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(x*x, axis=0) / N + eps)
            tl.store(out_ptr + row*N + cols, (x * rstd) * one_plus_w, mask=col_mask)
```

| shape | rpg | torch_ms | naive_ms | **multi_ms** | naive vs torch | **multi vs torch** |
|---|---|---|---|---|---|---|
| 8192×128 | 8 | 0.223 | 0.607 | **0.162** | 0.37× 🔴 | **1.38× ✅** |
| 4096×128 | 16 | 0.228 | 0.302 | **0.175** | 0.76× | **1.30× ✅** |
| 8192×256 | 32 | 0.229 | 0.603 | **0.167** | 0.38× 🔴 | **1.37× ✅** |

经验：`rows_per_prog` 和 N 成反比（N 越小 rpg 越大），建议 4/8/16/32 扫最优。

## 5. 端到端推理加速期望（Amdahl）

典型 LLM decode 时间分布：

| 组件 | 占比 | 本实验可加速？ |
|---|---|---|
| QKV / MLP matmul | 60–75% | ❌ 需 FlashAttention / fused GEMM |
| Attention softmax + PV | 15–25% | ❌ 同上 |
| RMSNorm ×2 | 3–5% | ✅ 4.32× |
| SwiGLU | 1–2% | ✅ 1.6× |

按 Amdahl：

- RMSNorm：`4% × (1 - 1/4.32) ≈ 3.1%`
- SwiGLU：`1.5% × (1 - 1/1.6) ≈ 0.6%`
- **端到端总提升 ~3–5%**

想拿双位数端到端加速必须动 matmul（FlashAttention-on-Ascend），本次未涉及。

## 6. 综合结果

| 场景 | shape (fp16) | torch_ms | triton_ms | **speedup** |
|---|---|---|---|---|
| RMSNorm | 4096×4096 | 0.959 | 0.306 | **3.14×** |
| **add + RMSNorm 融合** | **4096×4096** | **1.331** | **0.308** | **4.32×** |
| SwiGLU silu·mul | 4096×12288 | 0.818 | 0.512 | **1.60×** |
| multi-row RMSNorm | 8192×128 | 0.223 | 0.162 | **1.38×** |

## 7. 核心结论

1. **单 op 别写 Triton** — torch_npu aten 手调过，新写只会慢 5–10×。
2. **融合是唯一出路** — 融合的 aten 数 ≈ 省下的 HBM 往返。
3. **小 N 用 multi-row** — grid 的 program 数别比 vector core（~40）多太多。
4. **端到端 ceiling 3–5%** — 想要更多必须做 FlashAttention / fused GEMM。
5. **AscendC 先搁置** — 工程量 5–10× 于 Triton，天花板提升有限，生产 profile 指向瓶颈时再写。

## 8. 交付物

内部测试节点 `/data/triton_ops_work/`：

```
01_vector_add/vector_add_npu.py        对照组
02_rmsnorm/rmsnorm_bench.py            RMSNorm 基础版
03_swiglu/swiglu_bench.py              SwiGLU
05_fusion/fused_bench.py               add+RMSNorm + multi-row
04_rmsnorm_ascendc/ascend-kernel/      AscendC 未完工脚手架
```

本地 `C:\Users\Administrator\Downloads\03code\ops\`：

```
modeling_qwen3_5.py                     分析对象
EXPERIMENT_REPORT.md                    本报告
```

---

*北京昇腾研发部 · 2026-04-21*
