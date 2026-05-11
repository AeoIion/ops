"""Micro-bench: npu_swiglu(cat) vs npu_silu * x for the gated-norm pre-mul."""
import time, torch, torch_npu

DEV = "npu:0"
WARMUP, ITER = 100, 1000


@torch.no_grad()
def bench(name, fn, *inputs):
    for _ in range(WARMUP):
        out = fn(*inputs)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITER):
        out = fn(*inputs)
    torch.npu.synchronize()
    print(f"{name:40s}: {(time.perf_counter()-t0)/ITER*1e6:7.1f} us/call")


def via_cat_swiglu(gate, x):
    cat = torch.cat([gate, x], dim=-1)
    return torch_npu.npu_swiglu(cat, dim=-1)


def via_silu_mul(gate, x):
    return torch_npu.npu_silu(gate) * x


def via_torch_silu_mul(gate, x):
    return torch.nn.functional.silu(gate) * x


# Decode shape: [1, 1, intermediate_size=5120]
gate_d = torch.randn(1, 1, 5120, dtype=torch.float16, device=DEV)
x_d = torch.randn(1, 1, 5120, dtype=torch.float16, device=DEV)

# Prefill shape: [1, 512, 5120]
gate_p = torch.randn(1, 512, 5120, dtype=torch.float16, device=DEV)
x_p = torch.randn(1, 512, 5120, dtype=torch.float16, device=DEV)

print("--- decode shape (1, 1, 5120) ---")
bench("cat+npu_swiglu", via_cat_swiglu, gate_d, x_d)
bench("npu_silu*x", via_silu_mul, gate_d, x_d)
bench("torch silu*x", via_torch_silu_mul, gate_d, x_d)

print("--- prefill shape (1, 512, 5120) ---")
bench("cat+npu_swiglu", via_cat_swiglu, gate_p, x_p)
bench("npu_silu*x", via_silu_mul, gate_p, x_p)
bench("torch silu*x", via_torch_silu_mul, gate_p, x_p)
