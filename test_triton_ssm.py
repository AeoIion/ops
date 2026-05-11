"""Correctness test: Triton SSM decode kernel vs PyTorch reference."""
import torch
import torch_npu  # noqa
from triton_ssm_kernel import fused_ssm_decode_step


def reference_step(dt, A_neg, B, C, D_vec, x, ssm_old):
    """Pure PyTorch reference matching the kernel math."""
    # All fp16 inputs except A_neg (fp32). Compute new SSM and y.
    bsz, H = dt.shape
    _, _, D_dim = x.shape
    N = B.shape[-1]

    dt_f = dt.float()
    dA = torch.exp(dt_f * A_neg.unsqueeze(0))                      # [bsz, H] fp32

    dt_B = dt_f.unsqueeze(-1) * B.float().unsqueeze(1)             # [bsz, H, N] fp32
    new_ssm_f = (
        ssm_old.float() * dA.unsqueeze(-1).unsqueeze(-1)
        + dt_B.unsqueeze(2) * x.float().unsqueeze(-1)
    )                                                              # [bsz, H, D, N] fp32
    new_ssm = new_ssm_f.to(torch.float16)

    y_f = torch.einsum("bhdn,bn->bhd", new_ssm.float(), C.float()) # fp32
    y = (y_f + x.float() * D_vec.float().unsqueeze(0).unsqueeze(-1)).to(torch.float16)
    return new_ssm, y


def main():
    torch.manual_seed(0)
    device = "npu:0"

    # Match the model's actual shapes
    bsz = 1
    H = 80
    D_dim = 64
    N = 128

    dt = torch.rand(bsz, H, dtype=torch.float16, device=device) * 0.1 + 0.001
    A_log = torch.rand(H, dtype=torch.float32, device=device) * 4.0  # like log
    A_neg = -torch.exp(A_log)                                        # [H] fp32
    B = torch.randn(bsz, N, dtype=torch.float16, device=device)
    C = torch.randn(bsz, N, dtype=torch.float16, device=device)
    D_vec = torch.randn(H, dtype=torch.float16, device=device) * 0.1
    x = torch.randn(bsz, H, D_dim, dtype=torch.float16, device=device) * 0.5
    ssm_init = torch.randn(bsz, H, D_dim, N, dtype=torch.float16, device=device) * 0.1

    # Triton path: in-place modifies ssm_init copy
    ssm_triton = ssm_init.clone()
    y_triton = fused_ssm_decode_step(dt, A_neg, B, C, D_vec, x, ssm_triton)
    torch.npu.synchronize()

    # Reference
    ssm_ref, y_ref = reference_step(dt, A_neg, B, C, D_vec, x, ssm_init)
    torch.npu.synchronize()

    # Compare
    print("ssm max abs diff:", (ssm_triton.float() - ssm_ref.float()).abs().max().item())
    print("y   max abs diff:", (y_triton.float() - y_ref.float()).abs().max().item())
    print("ssm rel diff (mean):", ((ssm_triton.float() - ssm_ref.float()).abs() / (ssm_ref.float().abs() + 1e-3)).mean().item())
    print("y   rel diff (mean):", ((y_triton.float() - y_ref.float()).abs() / (y_ref.float().abs() + 1e-3)).mean().item())

    torch.testing.assert_close(ssm_triton, ssm_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(y_triton, y_ref, rtol=2e-2, atol=2e-2)
    print("PASS")


if __name__ == "__main__":
    main()
