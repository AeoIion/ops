"""Micro-benchmark conv1d-decode-step alternatives in isolation.

Compares:
  1. Original PyTorch sequence: roll + slot + (state*weight).sum + bias + silu
  2. nn.functional.conv1d (groups=conv_dim, depthwise) + silu
  3. Our channel-blocked Triton kernel
"""
import time
import torch
import torch_npu  # noqa
import torch.nn.functional as F

from triton_conv_kernel import fused_conv1d_decode_step

DEV = "npu:0"
BSZ = 1
CONV_DIM = 5376
K = 4
WARMUP = 50
ITER = 500


def make_inputs():
    new_in = torch.randn(BSZ, CONV_DIM, dtype=torch.float16, device=DEV)
    state = torch.randn(BSZ, CONV_DIM, K, dtype=torch.float16, device=DEV)
    w = torch.randn(CONV_DIM, K, dtype=torch.float16, device=DEV) * 0.1
    b = torch.randn(CONV_DIM, dtype=torch.float16, device=DEV) * 0.05
    return new_in, state, w, b


def py_roll_sum_silu(new_in, state, w, b):
    new_state = state.roll(shifts=-1, dims=-1).clone()
    new_state[:, :, -1] = new_in
    out = (new_state * w.unsqueeze(0)).sum(dim=-1)
    out = out + b
    out = F.silu(out)
    return out, new_state


def py_funccnv_silu(new_in, state, w, b):
    """Use F.conv1d as depthwise. Need state shape [bsz, conv_dim, K] and weight [conv_dim, 1, K]."""
    new_state = state.roll(shifts=-1, dims=-1).clone()
    new_state[:, :, -1] = new_in
    # F.conv1d expects (N, C_in, L_in), weight (C_out, C_in/groups, K)
    # Depthwise: groups = C_in = C_out = conv_dim, weight (conv_dim, 1, K)
    w3 = w.unsqueeze(1)  # [conv_dim, 1, K]
    out = F.conv1d(new_state, w3, bias=b, groups=CONV_DIM)  # [bsz, conv_dim, 1]
    out = out.squeeze(-1)
    out = F.silu(out)
    return out, new_state


@torch.no_grad()
def bench_one(name, fn):
    new_in, state, w, b = make_inputs()
    for _ in range(WARMUP):
        out, _ = fn(new_in, state.clone(), w, b)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITER):
        out, _ = fn(new_in, state.clone(), w, b)
    torch.npu.synchronize()
    dt = (time.perf_counter() - t0) / ITER * 1e6  # us
    print(f"{name:35s}: {dt:8.1f} us/call")


@torch.no_grad()
def bench_triton():
    new_in, state, w, b = make_inputs()
    # warmup
    for _ in range(WARMUP):
        s = state.clone()
        out = fused_conv1d_decode_step(new_in, s, w, b)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITER):
        s = state.clone()
        out = fused_conv1d_decode_step(new_in, s, w, b)
    torch.npu.synchronize()
    dt = (time.perf_counter() - t0) / ITER * 1e6
    print(f"{'triton fused (channel-blocked)':35s}: {dt:8.1f} us/call")


if __name__ == "__main__":
    bench_one("py_roll_sum_silu (current orig)", py_roll_sum_silu)
    bench_one("py_funccnv_silu (F.conv1d dwise)", py_funccnv_silu)
    bench_triton()
