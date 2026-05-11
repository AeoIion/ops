"""Long-prompt benchmark (fused only). Baseline OOMs at prompt_len>=2048.

Demonstrates the prefill-fusion's secondary win: dramatically lower peak HBM
because the fused einsum path doesn't materialize the [b, c, l, l, h, n]
intermediate tensor.
"""
import argparse, time

import torch
import torch_npu  # noqa
from transformers import AutoTokenizer, Mamba2ForCausalLM

import npu_mamba2_patches


MODEL_DIR = "/data/triton_ops_work/mamba2-2.7b"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-len", type=int, default=2048)
    ap.add_argument("--gen-len", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = Mamba2ForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float16).to("npu:0").eval()

    # Build a long prompt by repeating
    base = tok("The history of computing began with mechanical calculators. ", return_tensors="pt").input_ids
    reps = (args.prompt_len + base.shape[1] - 1) // base.shape[1]
    ids = base.repeat(1, reps)[:, :args.prompt_len].to("npu:0")
    print(f"[input] prompt_len={ids.shape[1]} gen_len={args.gen_len}")

    npu_mamba2_patches.apply()
    print(f"[hbm before] {torch.npu.memory_allocated()/1e9:.2f} GB")

    # Prefill timing
    with torch.no_grad():
        for _ in range(2):
            _ = model(input_ids=ids, use_cache=True)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            _ = model(input_ids=ids, use_cache=True)
        torch.npu.synchronize()
    dt_prefill = (time.perf_counter() - t0) / 5
    print(f"[fused prefill] {dt_prefill*1000:.1f} ms / call ({ids.shape[1]/dt_prefill:.0f} tok/s)")
    print(f"[hbm peak]      {torch.npu.max_memory_allocated()/1e9:.2f} GB")

    # Generate
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(2):
        gen = model.generate(ids, max_new_tokens=args.gen_len, do_sample=False, use_cache=True)
    torch.npu.synchronize()
    elapsed = time.perf_counter() - t0
    print(f"[fused gen]     {elapsed/2:.2f} s / iter (gen_len={args.gen_len})")
    print(f"[sample]        {tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)[:120]!r}")


if __name__ == "__main__":
    main()
