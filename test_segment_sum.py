"""Numerical equivalence test: patched segment_sum vs original."""
import torch
import torch_npu  # noqa
from transformers.models.mamba2.modeling_mamba2 import segment_sum as orig_segment_sum
from npu_mamba2_patches import _patched_segment_sum


def main():
    torch.manual_seed(0)
    # Match the prefill chunk-scan call shapes:
    #   segment_sum(A) where A is [bsz, num_heads, n_chunks, chunk_size]
    #   segment_sum(pad(A_cumsum[..., -1], (1, 0))) shape [bsz, num_heads, n_chunks+1]
    for shape in [(1, 80, 2, 256), (1, 80, 3), (1, 80, 4, 64), (3, 4, 5)]:
        x = torch.randn(*shape, dtype=torch.float32, device="npu:0") * 0.1
        y_ref = orig_segment_sum(x)
        y_new = _patched_segment_sum(x)
        torch.npu.synchronize()
        # Compare. Note: -inf entries match exactly (both ops produce -inf in the same positions).
        finite_mask = torch.isfinite(y_ref)
        diff = (y_ref[finite_mask] - y_new[finite_mask]).abs()
        inf_match = ((y_ref == float("-inf")) == (y_new == float("-inf"))).all().item()
        print(f"shape={shape} finite_max_diff={diff.max().item():.2e} inf_pattern_match={inf_match}")
        torch.testing.assert_close(y_new[finite_mask], y_ref[finite_mask], rtol=1e-4, atol=1e-5)
        assert inf_match
    print("PASS")


if __name__ == "__main__":
    main()
