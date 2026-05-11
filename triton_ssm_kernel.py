"""Triton-Ascend kernel for Mamba-2 decode-step SSM update + output.

Fuses these ops in one launch per (batch, head):
    new_ssm[b,h,d,n] = old_ssm[b,h,d,n] * exp(dt[b,h] * A[h])
                     + dt[b,h] * B[b,n] * x[b,h,d]
    y[b,h,d]         = sum_n(new_ssm[b,h,d,n] * C[b,n])
                     + x[b,h,d] * D[h]

In-place on ssm_state. Only supports n_groups == 1 for now.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _mamba2_ssm_decode_kernel(
    SSM_PTR,      # [bsz, H, D, N] fp16  (in-place)
    DT_PTR,       # [bsz, H]       fp16
    A_NEG_PTR,    # [H]            fp32  (= -exp(A_log))
    B_PTR,        # [bsz, N]       fp16
    C_PTR,        # [bsz, N]       fp16
    D_PTR,        # [H]            fp16
    X_PTR,        # [bsz, H, D]    fp16
    Y_PTR,        # [bsz, H, D]    fp16  (output)
    H: tl.constexpr,
    D_DIM: tl.constexpr,
    N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    # Per-head/per-(b,h) scalars
    a_neg = tl.load(A_NEG_PTR + pid_h)                                  # fp32
    dt = tl.load(DT_PTR + pid_b * H + pid_h).to(tl.float32)             # fp32
    dA = tl.exp(dt * a_neg)                                             # fp32
    d_h = tl.load(D_PTR + pid_h).to(tl.float32)                         # fp32

    # Load B, C as [N] vectors (G == 1 case)
    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    b_vec = tl.load(B_PTR + pid_b * N + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    c_vec = tl.load(C_PTR + pid_b * N + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    dt_B = dt * b_vec                                                   # [BLOCK_N] fp32

    # Load X[b, h, :] = [D] vector
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_DIM
    x_off = pid_b * H * D_DIM + pid_h * D_DIM + d_offs
    x_vec = tl.load(X_PTR + x_off, mask=d_mask, other=0.0).to(tl.float32)  # [BLOCK_D] fp32

    # SSM tile [D, N]
    ssm_off = (
        pid_b * H * D_DIM * N
        + pid_h * D_DIM * N
        + d_offs[:, None] * N
        + n_offs[None, :]
    )
    ssm_mask = d_mask[:, None] & n_mask[None, :]
    ssm_old = tl.load(SSM_PTR + ssm_off, mask=ssm_mask, other=0.0).to(tl.float32)

    # new_ssm[d, n] = old[d, n] * dA  +  dt_B[n] * x[d]
    ssm_new = ssm_old * dA + dt_B[None, :] * x_vec[:, None]              # [BLOCK_D, BLOCK_N] fp32

    # Store new SSM (in-place, fp16)
    tl.store(SSM_PTR + ssm_off, ssm_new.to(tl.float16), mask=ssm_mask)

    # y[d] = sum_n(ssm_new[d, n] * c[n]) + x[d] * D[h]
    y_per_d = tl.sum(ssm_new * c_vec[None, :], axis=1)                   # [BLOCK_D]
    y = y_per_d + x_vec * d_h                                            # [BLOCK_D]

    y_off = pid_b * H * D_DIM + pid_h * D_DIM + d_offs
    tl.store(Y_PTR + y_off, y.to(tl.float16), mask=d_mask)


def fused_ssm_decode_step(dt, A_neg, B, C, D_vec, x, ssm_state):
    """Run one decode SSM step. Updates ssm_state in place and returns y.

    Args (all on the same NPU device):
        dt: [bsz, H]            fp16  (already softplus+clamp+bias-added)
        A_neg: [H]              fp32  (= -exp(A_log.float()))
        B: [bsz, N]             fp16
        C: [bsz, N]             fp16
        D_vec: [H]              fp16
        x: [bsz, H, D]          fp16
        ssm_state: [bsz, H, D, N] fp16  (modified in place)

    Returns:
        y: [bsz, H, D]          fp16
    """
    bsz, H = dt.shape
    _, _, D_dim = x.shape
    N = B.shape[-1]

    # Defensive contiguity (kernel uses raw row-major offsets).
    dt = dt.contiguous()
    A_neg = A_neg.contiguous()
    B = B.contiguous()
    C = C.contiguous()
    D_vec = D_vec.contiguous()
    x = x.contiguous()
    ssm_state = ssm_state.contiguous()

    y = torch.empty_like(x)

    grid = (bsz, H)
    BLOCK_D = triton.next_power_of_2(D_dim)
    BLOCK_N = triton.next_power_of_2(N)

    _mamba2_ssm_decode_kernel[grid](
        ssm_state, dt, A_neg, B, C, D_vec, x, y,
        H=H, D_DIM=D_dim, N=N,
        BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
    )
    return y
