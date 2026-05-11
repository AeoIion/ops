"""Try NPUGraph variants and also a baseline to confirm graphs work at all."""
import time
import torch
import torch_npu
import torch.nn as nn


@torch.no_grad()
def smoke():
    """Smoke test: capture a tiny model into NPUGraph; if this fails, graphs are unusable."""
    print("--- smoke (1-layer linear) ---")
    m = nn.Linear(2560, 2560).half().npu().eval()
    x = torch.randn(1, 1, 2560, dtype=torch.float16, device="npu:0")
    try:
        g = torch_npu.npu.NPUGraph()
        # warmup
        for _ in range(5):
            y = m(x)
        torch.npu.synchronize()
        with torch_npu.npu.graph(g):
            y = m(x)
        torch.npu.synchronize()
        print("  capture OK")
        # replay timing
        for _ in range(5): g.replay()
        torch.npu.synchronize()
        N = 100
        t0 = time.perf_counter()
        for _ in range(N): g.replay()
        torch.npu.synchronize()
        print(f"  replay: {(time.perf_counter()-t0)/N*1e6:.1f} us/step")
        # eager
        for _ in range(5): m(x)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(N): m(x)
        torch.npu.synchronize()
        print(f"  eager:  {(time.perf_counter()-t0)/N*1e6:.1f} us/step")
    except Exception as e:
        print(f"  FAILED: {type(e).__name__}: {str(e)[:200]}")


@torch.no_grad()
def smoke_make_graphed():
    print("--- make_graphed_callables ---")
    m = nn.Linear(2560, 2560).half().npu().eval()
    x = torch.randn(1, 1, 2560, dtype=torch.float16, device="npu:0")
    try:
        graphed_m = torch_npu.npu.make_graphed_callables(m, (x,))
        for _ in range(5): graphed_m(x)
        torch.npu.synchronize()
        N = 100
        t0 = time.perf_counter()
        for _ in range(N): graphed_m(x)
        torch.npu.synchronize()
        print(f"  graphed:{(time.perf_counter()-t0)/N*1e6:.1f} us/step")
    except Exception as e:
        print(f"  FAILED: {type(e).__name__}: {str(e)[:200]}")


if __name__ == "__main__":
    smoke()
    smoke_make_graphed()
