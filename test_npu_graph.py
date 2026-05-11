"""POC: capture a single Mamba-2 decode step into an NPUGraph and time replay vs eager.

If replay is meaningfully faster than eager, graph capture is the next stage.
If replay is the same or slower, abort that direction.
"""
import time
import torch
import torch_npu
from transformers import AutoTokenizer, Mamba2ForCausalLM

import npu_mamba2_patches

MODEL_DIR = "/data/triton_ops_work/mamba2-2.7b"


@torch.no_grad()
def main():
    npu_mamba2_patches.apply()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = Mamba2ForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float16).to("npu:0").eval()

    prompt = tok("The history of computing began with mechanical calculators",
                 return_tensors="pt").input_ids.to("npu:0")

    # Prefill once to set up cache
    out = model(input_ids=prompt, use_cache=True)
    cache = out.cache_params
    cache_position = torch.tensor([prompt.shape[1]], device="npu:0", dtype=torch.long)

    # Pick the next token (we won't actually update it - graph replay reruns same input)
    next_tok = torch.tensor([[12345]], device="npu:0", dtype=torch.long)

    # ---- Warmup eager ----
    for _ in range(5):
        out = model(input_ids=next_tok, cache_params=cache, cache_position=cache_position, use_cache=True)
    torch.npu.synchronize()

    # ---- Time eager ----
    N = 50
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        out = model(input_ids=next_tok, cache_params=cache, cache_position=cache_position, use_cache=True)
    torch.npu.synchronize()
    eager_ms = (time.perf_counter() - t0) / N * 1000
    print(f"eager   : {eager_ms:.2f} ms/step")

    # ---- Try graph capture ----
    try:
        graph = torch_npu.npu.NPUGraph()
        # warmup once for graph mode
        out = model(input_ids=next_tok, cache_params=cache, cache_position=cache_position, use_cache=True)
        torch.npu.synchronize()

        with torch_npu.npu.graph(graph):
            out_graph = model(input_ids=next_tok, cache_params=cache, cache_position=cache_position, use_cache=True)
        torch.npu.synchronize()
        print(f"graph capture OK")

        # warmup replays
        for _ in range(5):
            graph.replay()
        torch.npu.synchronize()

        t0 = time.perf_counter()
        for _ in range(N):
            graph.replay()
        torch.npu.synchronize()
        graph_ms = (time.perf_counter() - t0) / N * 1000
        print(f"replay  : {graph_ms:.2f} ms/step")
        print(f"speedup : {eager_ms/graph_ms:.2f}x")
    except Exception as e:
        print(f"graph capture FAILED: {type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    main()
