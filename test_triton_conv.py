"""Correctness test: Triton conv1d decode kernel vs PyTorch reference."""
import torch
import torch_npu  # noqa
from triton_conv_kernel import fused_conv1d_decode_step


def reference_step(new_input, conv_state, weight, bias):
    """PyTorch reference matching transformers' update_conv_state + sum + bias + silu."""
    # Roll left, slot in
    new_state = conv_state.roll(shifts=-1, dims=-1).clone()
    new_state[:, :, -1] = new_input
    # Conv
    out = (new_state * weight.unsqueeze(0)).sum(dim=-1)  # [bsz, conv_dim]
    if bias is not None:
        out = out + bias
    out = torch.nn.functional.silu(out)
    return out, new_state


def main():
    torch.manual_seed(0)
    bsz = 1
    conv_dim = 5376
    K = 4
    device = "npu:0"

    new_input = torch.randn(bsz, conv_dim, dtype=torch.float16, device=device)
    conv_state = torch.randn(bsz, conv_dim, K, dtype=torch.float16, device=device)
    weight = torch.randn(conv_dim, K, dtype=torch.float16, device=device) * 0.1
    bias = torch.randn(conv_dim, dtype=torch.float16, device=device) * 0.05

    # Reference (does NOT mutate conv_state, returns new_state)
    out_ref, new_state_ref = reference_step(new_input, conv_state.clone(), weight, bias)
    torch.npu.synchronize()

    # Triton (mutates conv_state in place)
    state_in = conv_state.clone()
    out_triton = fused_conv1d_decode_step(new_input, state_in, weight, bias)
    torch.npu.synchronize()

    print("state max diff:", (state_in.float() - new_state_ref.float()).abs().max().item())
    print("out   max diff:", (out_triton.float() - out_ref.float()).abs().max().item())
    print("state rel diff (mean):",
          ((state_in.float() - new_state_ref.float()).abs() / (new_state_ref.float().abs() + 1e-3)).mean().item())
    print("out   rel diff (mean):",
          ((out_triton.float() - out_ref.float()).abs() / (out_ref.float().abs() + 1e-3)).mean().item())

    torch.testing.assert_close(state_in, new_state_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out_triton, out_ref, rtol=2e-2, atol=2e-2)
    print("PASS")


if __name__ == "__main__":
    main()
