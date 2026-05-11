"""Monkey-patch transformers Mamba2Mixer.torch_forward decode branch.

Optimizations vs original (non-Triton, pure PyTorch):
  - Skip head_dim/state_size expansions of per-head scalars (A, dt_bias, dt).
    dA = exp(dt[h] * A[h]) is constant over (head_dim, state_size); the
    original materialized [batch, num_heads, head_dim, state_size] tensors
    just to multiply through.
  - Use torch.einsum for the SSM-state -> output contraction instead of an
    explicit reshape + bmm + reshape round-trip.
  - For n_groups == 1 (the common case), keep B/C as [batch, state_size]
    and broadcast, avoiding the repeat_interleave().contiguous() copy that
    makes a [batch, num_heads, state_size] tensor.

Apply with:
    import npu_mamba2_patches; npu_mamba2_patches.apply()

Revert with:
    npu_mamba2_patches.revert()
"""
from typing import Optional

import torch
import torch.nn as nn
import torch_npu
from transformers.models.mamba2 import modeling_mamba2
from transformers.models.mamba2.modeling_mamba2 import (
    MambaRMSNormGated,
    Mamba2Cache,
    Mamba2Mixer,
    Mamba2RMSNorm,
    apply_mask_to_padding_states,
    pad_tensor_by_size,
    reshape_into_chunks,
)

try:
    from triton_ssm_kernel import fused_ssm_decode_step  # type: ignore
    from triton_conv_kernel import fused_conv1d_decode_step  # type: ignore
    _HAVE_TRITON = True
except ImportError:
    _HAVE_TRITON = False


_ORIG_TORCH_FORWARD = Mamba2Mixer.torch_forward
_ORIG_RMSNORM_FORWARD = Mamba2RMSNorm.forward
_ORIG_RMSNORM_GATED_FORWARD = MambaRMSNormGated.forward
_ORIG_SEGMENT_SUM = modeling_mamba2.segment_sum
USE_TRITON = True        # set False to fall back to PyTorch decode path
USE_NPU_NORM = True      # set False to fall back to PyTorch RMSNorm
USE_FAST_SEGSUM = True   # set False to fall back to original segment_sum
USE_FAST_PREFILL = True  # set False to delegate prefill to original torch_forward


def _decode_ssm_step(
    mixer: "Mamba2Mixer",
    dt: torch.Tensor,             # [bsz, 1, num_heads]
    B: torch.Tensor,              # [bsz, n_groups*state_size]
    C: torch.Tensor,              # [bsz, n_groups*state_size]
    x_states: torch.Tensor,       # [bsz, intermediate_size]
    cache_params: Mamba2Cache,
) -> torch.Tensor:
    """Single-step SSM update on decode. Returns y of shape [bsz, 1, intermediate_size]."""
    bsz = x_states.shape[0]
    H = mixer.num_heads
    D = mixer.head_dim
    N = mixer.ssm_state_size
    G = mixer.n_groups
    out_dtype = x_states.dtype

    # Squeeze seq dim and reshape inputs.
    dt = dt[:, 0, :]                                  # [bsz, H]
    x = x_states.view(bsz, H, D)                      # [bsz, H, D]
    B = B.view(bsz, G, N)
    C = C.view(bsz, G, N)

    # Time-step preprocessing on [bsz, H] only (not [bsz, H, D]).
    dt = nn.functional.softplus(dt + mixer.dt_bias)
    dt = dt.clamp(mixer.time_step_limit[0], mixer.time_step_limit[1])

    # Cache -exp(A_log) once per mixer (fp32 for kernel; eats one Cast per step).
    if not hasattr(mixer, "_neg_exp_A_log_fp32"):
        mixer._neg_exp_A_log_fp32 = (-torch.exp(mixer.A_log.float())).contiguous()  # [H], fp32
    A_neg_fp32 = mixer._neg_exp_A_log_fp32

    # Group->head expansion. For n_groups == 1 we keep B/C as [bsz, N].
    if G == 1:
        Bh = B[:, 0, :]                               # [bsz, N]
        Ch = C[:, 0, :]                               # [bsz, N]
    else:
        gf = H // G
        Bh = B.repeat_interleave(gf, dim=1)           # [bsz, H, N]
        Ch = C.repeat_interleave(gf, dim=1)           # [bsz, H, N]

    # Cache buffer (in-place updates land here).
    ssm_state = cache_params.ssm_states[mixer.layer_idx]
    if ssm_state.dtype != out_dtype:
        ssm_state = ssm_state.to(out_dtype)
        cache_params.ssm_states[mixer.layer_idx] = ssm_state

    if USE_TRITON and _HAVE_TRITON and G == 1:
        # Single fused kernel: SSM update + output projection + D skip.
        y = fused_ssm_decode_step(
            dt, A_neg_fp32, Bh, Ch, mixer.D, x, ssm_state,
        )
        # ssm_state was updated in-place; cache already references it.
    else:
        # Fallback PyTorch path (used for G > 1 or when triton unavailable).
        A_fp16 = A_neg_fp32.to(out_dtype)
        dA = torch.exp(dt * A_fp16.unsqueeze(0))      # [bsz, H]
        if G == 1:
            dt_B = dt.unsqueeze(-1) * Bh.unsqueeze(1)
        else:
            dt_B = dt.unsqueeze(-1) * Bh
        new_ssm = (
            ssm_state * dA.unsqueeze(-1).unsqueeze(-1)
            + dt_B.unsqueeze(2) * x.unsqueeze(-1)
        )
        cache_params.update_ssm_state(layer_idx=mixer.layer_idx, new_ssm_state=new_ssm)
        if G == 1:
            y = torch.einsum("bhdn,bn->bhd", new_ssm, Ch)
        else:
            y = torch.einsum("bhdn,bhn->bhd", new_ssm, Ch)
        y = y + x * mixer.D[None, :, None]

    return y.reshape(bsz, 1, -1)


def _patched_prefill_forward(
    self,
    hidden_states: torch.Tensor,
    cache_params: Optional[Mamba2Cache],
    cache_position: Optional[torch.LongTensor],
    attention_mask: Optional[torch.Tensor],
):
    """Optimized prefill path. Identical math to original torch_forward prefill branch
    but the 6 broadcast+sum chains are rewritten as einsums so NPU can dispatch them
    to BatchMatMul (cube core) instead of mul+reduce (vector core)."""
    batch_size, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype

    # in_proj split (unchanged)
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    projected_states = self.in_proj(hidden_states)
    d_mlp = (
        projected_states.shape[-1]
        - 2 * self.intermediate_size
        - 2 * self.n_groups * self.ssm_state_size
        - self.num_heads
    ) // 2
    _, _, gate, hidden_states_B_C, dt = projected_states.split(
        [d_mlp, d_mlp, self.intermediate_size, self.conv_dim, self.num_heads],
        dim=-1,
    )

    # Conv1d (prefill: full sequence with nn.Conv1d)
    if cache_params is not None:
        hbc_T = hidden_states_B_C.transpose(1, 2)
        conv_states = nn.functional.pad(
            hbc_T, (cache_params.conv_kernel_size - hbc_T.shape[-1], 0)
        )
        cache_params.update_conv_state(
            layer_idx=self.layer_idx, new_conv_state=conv_states, cache_init=True
        )
    hidden_states_B_C = self.act(
        self.conv1d(hidden_states_B_C.transpose(1, 2))[..., :seq_len].transpose(1, 2)
    )
    hidden_states_B_C = apply_mask_to_padding_states(hidden_states_B_C, attention_mask)

    x_states, B_proj, C_proj = torch.split(
        hidden_states_B_C,
        [self.intermediate_size, self.n_groups * self.ssm_state_size, self.n_groups * self.ssm_state_size],
        dim=-1,
    )

    # SSD chunk-scan (einsum-rewritten)
    A = -torch.exp(self.A_log.float())                    # [H]

    dt = nn.functional.softplus(dt + self.dt_bias)
    dt = dt.clamp(self.time_step_limit[0], self.time_step_limit[1])

    hs = x_states.reshape(batch_size, seq_len, -1, self.head_dim).float()
    Bg = B_proj.reshape(batch_size, seq_len, -1, self.ssm_state_size).float()
    Cg = C_proj.reshape(batch_size, seq_len, -1, self.ssm_state_size).float()
    Bg = Bg.repeat_interleave(self.num_heads // self.n_groups, dim=2, output_size=self.num_heads)
    Cg = Cg.repeat_interleave(self.num_heads // self.n_groups, dim=2, output_size=self.num_heads)
    pad_size = (self.chunk_size - seq_len % self.chunk_size) % self.chunk_size

    D_residual = self.D[..., None] * pad_tensor_by_size(hs, pad_size)

    hs = hs * dt[..., None]
    A = A.to(hs.dtype) * dt

    hs_c, A_c, Bg_c, Cg_c = [
        reshape_into_chunks(t, pad_size, self.chunk_size) for t in (hs, A, Bg, Cg)
    ]
    A_c = A_c.permute(0, 3, 1, 2)                         # [b, h, c, l]
    A_cumsum = torch.cumsum(A_c, dim=-1)

    # 1. Diagonal blocks (intra-chunk)
    L = torch.exp(modeling_mamba2.segment_sum(A_c))       # [b, h, c, l, l]

    # G[b,c,l,s,h] = sum_n(C[b,c,l,h,n] * B[b,c,s,h,n])    (contraction over state dim)
    G = torch.einsum("bclhn,bcshn->bclsh", Cg_c, Bg_c)

    # M = G * L_perm   (the original .sum(dim=-1) was on a dummy size-1 axis: no-op)
    L_perm = L.permute(0, 2, 3, 4, 1)                     # [b, c, l, s, h]
    M = G * L_perm

    # Y_diag[b,c,l,h,d] = sum_s(M[b,c,l,s,h] * X[b,c,s,h,d])
    Y_diag = torch.einsum("bclsh,bcshd->bclhd", M, hs_c)

    # 2. Right factor of off-diagonal blocks (states from inputs)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    B_decay = Bg_c * decay_states.permute(0, -2, -1, 1)[..., None]
    # states[b,c,h,d,n] = sum_l(B_decay[b,c,l,h,n] * X[b,c,l,h,d])
    states = torch.einsum("bclhn,bclhd->bchdn", B_decay, hs_c)

    # 3. Inter-chunk recurrence
    if cache_params is not None and cache_position is not None and cache_position[0] > 0:
        previous_states = cache_params.ssm_states[self.layer_idx][:, None, ...].to(device=states.device)
    else:
        previous_states = torch.zeros_like(states[:, :1])
    states = torch.cat([previous_states, states], dim=1)
    decay_chunk = torch.exp(modeling_mamba2.segment_sum(nn.functional.pad(A_cumsum[:, :, :, -1], (1, 0))))
    decay_chunk = decay_chunk.transpose(1, 3)             # [b, c+1_in, c+1_out, h]
    # new_states[b, c_out, h, d, n] = sum_{c_in}(decay_chunk[b, c_in, c_out, h] * states[b, c_in, h, d, n])
    new_states = torch.einsum("apqh,aphdn->aqhdn", decay_chunk, states)
    states, ssm_state = new_states[:, :-1], new_states[:, -1]

    # 4. Left factor of off-diagonal blocks (state -> output)
    state_decay_out = torch.exp(A_cumsum)
    state_decay_out_perm = state_decay_out.permute(0, 2, 3, 1)   # [b, c, l, h]
    Y_off_pre = torch.einsum("bclhn,bchdn->bclhd", Cg_c, states)
    Y_off = Y_off_pre * state_decay_out_perm[..., None]

    y = Y_diag + Y_off
    y = y.reshape(batch_size, -1, self.num_heads, self.head_dim)
    y = y + D_residual
    if pad_size > 0:
        y = y[:, :seq_len, :, :]
    y = y.reshape(batch_size, seq_len, -1)

    if ssm_state is not None and cache_params is not None:
        cache_params.update_ssm_state(layer_idx=self.layer_idx, new_ssm_state=ssm_state)

    scan_output = self.norm(y, gate)
    contextualized_states = self.out_proj(scan_output.to(dtype))
    return contextualized_states


def _patched_torch_forward(
    self,
    hidden_states: torch.Tensor,
    cache_params: Optional[Mamba2Cache] = None,
    cache_position: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
):
    is_decode = (
        cache_params is not None
        and cache_position is not None
        and cache_position[0] > 0
    )
    if not is_decode:
        if USE_FAST_PREFILL:
            return _patched_prefill_forward(self, hidden_states, cache_params, cache_position, attention_mask)
        return _ORIG_TORCH_FORWARD(self, hidden_states, cache_params, cache_position, attention_mask)

    # ------- Decode-only optimized path -------
    batch_size, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype

    # in_proj split (unchanged)
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    projected_states = self.in_proj(hidden_states)
    d_mlp = (
        projected_states.shape[-1]
        - 2 * self.intermediate_size
        - 2 * self.n_groups * self.ssm_state_size
        - self.num_heads
    ) // 2
    _, _, gate, hidden_states_B_C, dt = projected_states.split(
        [d_mlp, d_mlp, self.intermediate_size, self.conv_dim, self.num_heads],
        dim=-1,
    )

    # Conv1d state update — fused decode kernel (roll + slot + conv + bias + silu).
    if USE_TRITON and _HAVE_TRITON:
        # hidden_states_B_C is [bsz, 1, conv_dim] from in_proj split; squeeze seq dim.
        new_in = hidden_states_B_C[:, 0, :].contiguous()
        weight_2d = self.conv1d.weight.squeeze(1)  # [conv_dim, K]
        bias = self.conv1d.bias if self.use_conv_bias else None
        hidden_states_B_C = fused_conv1d_decode_step(
            new_in, cache_params.conv_states[self.layer_idx], weight_2d, bias
        )
    else:
        cache_params.update_conv_state(
            layer_idx=self.layer_idx, new_conv_state=hidden_states_B_C, cache_init=False
        )
        conv_states = cache_params.conv_states[self.layer_idx].to(device=self.conv1d.weight.device)
        hidden_states_B_C = torch.sum(conv_states * self.conv1d.weight.squeeze(1), dim=-1)
        if self.use_conv_bias:
            hidden_states_B_C = hidden_states_B_C + self.conv1d.bias
        hidden_states_B_C = self.act(hidden_states_B_C)
    hidden_states_B_C = apply_mask_to_padding_states(hidden_states_B_C, attention_mask)

    x_states, B, C = torch.split(
        hidden_states_B_C,
        [self.intermediate_size, self.n_groups * self.ssm_state_size, self.n_groups * self.ssm_state_size],
        dim=-1,
    )

    # Optimized SSM step
    y = _decode_ssm_step(
        mixer=self,
        dt=dt,
        B=B,
        C=C,
        x_states=x_states,
        cache_params=cache_params,
    )

    # Norm + gate + out_proj (unchanged)
    scan_output = self.norm(y, gate)
    contextualized_states = self.out_proj(scan_output.to(dtype))
    return contextualized_states


def _patched_segment_sum(input_tensor):
    """Faster segment_sum: prefix-cumsum + outer subtract instead of expand-then-cumsum.

    Math: result[..., i, j] = sum(input[..., j+1:i+1])  for j <= i, else -inf.
    Equivalent to: cumsum[..., i] - cumsum[..., j], masked to lower triangle.

    Saves the chunk_size×chunk_size cumsum the original does.
    """
    chunk_size = input_tensor.size(-1)
    cs = torch.cumsum(input_tensor, dim=-1)
    diff = cs[..., :, None] - cs[..., None, :]
    mask = torch.tril(
        torch.ones(chunk_size, chunk_size, device=input_tensor.device, dtype=torch.bool),
        diagonal=0,
    )
    return diff.masked_fill(~mask, -torch.inf)


def _patched_rmsnorm_forward(self, hidden_states):
    """Replace torch RMSNorm with torch_npu.npu_rms_norm fused op.

    npu_rms_norm requires matching dtype between x and gamma; prefill paths
    feed fp32 hidden_states, so we align to weight dtype before the call.
    """
    target_dtype = self.weight.dtype
    if hidden_states.dtype != target_dtype:
        hidden_states = hidden_states.to(target_dtype)
    out, _ = torch_npu.npu_rms_norm(hidden_states, self.weight, self.variance_epsilon)
    return out


def _patched_rmsnorm_gated_forward(self, hidden_states, gate=None):
    """Replace gated RMSNorm with F.silu(gate)*x + npu_rms_norm.

    F.silu * mul measured ~2.2x faster than cat + npu_swiglu at this shape (30us vs 68us);
    no extra cat allocation, and F.silu already dispatches to the optimal aclnn kernel.
    """
    target_dtype = self.weight.dtype
    if hidden_states.dtype != target_dtype:
        hidden_states = hidden_states.to(target_dtype)
    if gate is not None:
        if gate.dtype != target_dtype:
            gate = gate.to(target_dtype)
        hidden_states = nn.functional.silu(gate) * hidden_states
    out, _ = torch_npu.npu_rms_norm(hidden_states, self.weight, self.variance_epsilon)
    return out


def apply():
    """Install all patches: SSM Triton kernel, npu_rms_norm, npu_swiglu+rms_norm gated, fast segment_sum."""
    Mamba2Mixer.torch_forward = _patched_torch_forward
    if USE_NPU_NORM:
        Mamba2RMSNorm.forward = _patched_rmsnorm_forward
        MambaRMSNormGated.forward = _patched_rmsnorm_gated_forward
    if USE_FAST_SEGSUM:
        modeling_mamba2.segment_sum = _patched_segment_sum
    return True


def revert():
    """Restore all original implementations."""
    Mamba2Mixer.torch_forward = _ORIG_TORCH_FORWARD
    Mamba2RMSNorm.forward = _ORIG_RMSNORM_FORWARD
    MambaRMSNormGated.forward = _ORIG_RMSNORM_GATED_FORWARD
    modeling_mamba2.segment_sum = _ORIG_SEGMENT_SUM
    return True


def is_applied() -> bool:
    return Mamba2Mixer.torch_forward is _patched_torch_forward
