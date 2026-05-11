"""Smoke + correctness test for torch_npu.npu_rms_norm vs reference RMSNorm."""
import inspect
import torch
import torch_npu


# Print signature so we know how to call it
print("npu_rms_norm signature:", inspect.signature(torch_npu.npu_rms_norm))
print("npu_add_rms_norm signature:", inspect.signature(torch_npu.npu_add_rms_norm))


def ref_rms_norm(x, weight, eps):
    # As implemented in transformers Mamba2 (block-level RMSNorm, no gate)
    dtype = x.dtype
    x = x.to(torch.float32)
    var = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return (weight * x.to(dtype)).to(dtype)


def main():
    torch.manual_seed(0)
    eps = 1e-6
    H = 2560

    x = torch.randn(1, 1, H, dtype=torch.float16, device="npu:0")
    w = torch.randn(H, dtype=torch.float16, device="npu:0") * 0.1 + 1.0

    y_ref = ref_rms_norm(x, w, eps)

    # try: y_npu, _ = torch_npu.npu_rms_norm(x, w, eps)
    out = torch_npu.npu_rms_norm(x, w, eps)
    if isinstance(out, tuple):
        y_npu = out[0]
        print(f"npu_rms_norm returns tuple of len {len(out)}; using [0]")
    else:
        y_npu = out

    diff = (y_ref.float() - y_npu.float()).abs()
    print(f"max abs diff: {diff.max().item():.6f}")
    print(f"mean abs diff: {diff.mean().item():.6f}")
    print(f"y_ref[0,0,:5]: {y_ref[0,0,:5]}")
    print(f"y_npu[0,0,:5]: {y_npu[0,0,:5]}")


if __name__ == "__main__":
    main()
