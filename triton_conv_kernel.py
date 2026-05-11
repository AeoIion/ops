"""Triton-Ascend kernel for Mamba-2 decode-step depthwise Conv1d update.

Replaces this Python sequence per layer per decode step:
    cache.update_conv_state(...)          # roll + slot
    out = sum(state * weight, dim=-1)     # depthwise conv
    out = out + bias                      # bias add
    out = silu(out)                       # activation

In-place on cache.conv_states[layer_idx]. Returns out in [bsz, conv_dim].
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _mamba2_conv1d_decode_kernel(
    NEW_INPUT_PTR,   # [bsz, conv_dim]      fp16
    CONV_STATE_PTR,  # [bsz, conv_dim, K]   fp16  (in/out)
    WEIGHT_PTR,      # [conv_dim, K]        fp16  (already squeezed)
    BIAS_PTR,        # [conv_dim]           fp16
    OUT_PTR,         # [bsz, conv_dim]      fp16
    CONV_DIM: tl.constexpr,
    K: tl.constexpr,
    USE_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_cb = tl.program_id(1)

    c_offs = pid_cb * BLOCK_C + tl.arange(0, BLOCK_C)                    # [BLOCK_C]
    c_mask = c_offs < CONV_DIM
    k_offs = tl.arange(0, K)                                             # [K]

    # State tile: [BLOCK_C, K]
    state_offs = pid_b * CONV_DIM * K + c_offs[:, None] * K + k_offs[None, :]
    tile_mask = c_mask[:, None]
    old_state = tl.load(CONV_STATE_PTR + state_offs, mask=tile_mask, other=0.0)

    # Roll: build new_state by reading old_state[..., k+1] for k<K-1, else new_val
    is_last = k_offs == (K - 1)
    next_k = tl.where(is_last, 0, k_offs + 1)
    shifted_offs = pid_b * CONV_DIM * K + c_offs[:, None] * K + next_k[None, :]
    shifted = tl.load(CONV_STATE_PTR + shifted_offs, mask=tile_mask, other=0.0)
    new_val = tl.load(NEW_INPUT_PTR + pid_b * CONV_DIM + c_offs, mask=c_mask, other=0.0)
    new_state = tl.where(is_last[None, :], new_val[:, None].to(shifted.dtype), shifted)

    # Depthwise conv: out[c] = sum_k(new_state[c, k] * weight[c, k]) (+ bias[c])
    weight = tl.load(WEIGHT_PTR + c_offs[:, None] * K + k_offs[None, :], mask=tile_mask, other=0.0)
    acc = tl.sum(new_state.to(tl.float32) * weight.to(tl.float32), axis=1)  # [BLOCK_C]
    if USE_BIAS:
        bias = tl.load(BIAS_PTR + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        acc = acc + bias

    # Silu
    sig = 1.0 / (1.0 + tl.exp(-acc))
    out = (acc * sig).to(tl.float16)

    # Store
    tl.store(CONV_STATE_PTR + state_offs, new_state, mask=tile_mask)
    tl.store(OUT_PTR + pid_b * CONV_DIM + c_offs, out, mask=c_mask)


def fused_conv1d_decode_step(new_input, conv_state, weight, bias):
    """Run the per-step depthwise conv update.

    Args:
        new_input:  [bsz, conv_dim]              fp16
        conv_state: [bsz, conv_dim, K]           fp16, modified in place
        weight:     [conv_dim, K]                fp16  (squeeze of nn.Conv1d weight)
        bias:       [conv_dim] or None           fp16

    Returns:
        out: [bsz, conv_dim] fp16
    """
    bsz, conv_dim = new_input.shape
    K = conv_state.shape[-1]

    new_input = new_input.contiguous()
    conv_state = conv_state.contiguous()
    weight = weight.contiguous()
    if bias is not None:
        bias = bias.contiguous()

    out = torch.empty(bsz, conv_dim, dtype=new_input.dtype, device=new_input.device)

    BLOCK_C = 128
    grid = (bsz, triton.cdiv(conv_dim, BLOCK_C))

    _mamba2_conv1d_decode_kernel[grid](
        new_input,
        conv_state,
        weight,
        bias if bias is not None else weight,  # placeholder pointer when unused
        out,
        CONV_DIM=conv_dim,
        K=K,
        USE_BIAS=(bias is not None),
        BLOCK_C=BLOCK_C,
    )
    return out
