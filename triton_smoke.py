import triton, triton.language as tl
import torch, torch_npu

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

x = torch.randn(1024, dtype=torch.float16, device='npu:0')
y = torch.randn(1024, dtype=torch.float16, device='npu:0')
out = torch.empty_like(x)
add_kernel[(8,)](x, y, out, n_elements=1024, BLOCK=128)
torch.testing.assert_close(out, x + y, rtol=1e-3, atol=1e-3)
print('OK')
