"""A/B compare baseline vs fused-decode patch on Mamba-2.

Same model, same prompt, same gen_len. Run baseline first, then patch and rerun.
Reports decode tok/s, prefill latency, generated-text equality, and HBM.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from transformers import AutoTokenizer, Mamba2ForCausalLM

import npu_mamba2_patches


MODEL_DIR = "/data/triton_ops_work/mamba2-2.7b"
OUT_DIR = Path("/data/triton_ops_work/mamba2-2.7b-fusion/ab")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROMPT = (
    "The history of computing began with mechanical calculators, evolved through "
    "vacuum tubes and transistors, and now encompasses massively parallel "
    "accelerators. In the age of large language models, "
)


@torch.no_grad()
def time_prefill(model, ids, n_warmup=2, n_iter=5):
    for _ in range(n_warmup):
        _ = model(input_ids=ids, use_cache=True)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = model(input_ids=ids, use_cache=True)
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / n_iter


@torch.no_grad()
def time_generate(model, ids, gen_len, n_warmup=1, n_iter=3):
    for _ in range(n_warmup):
        _ = model.generate(ids, max_new_tokens=gen_len, do_sample=False, use_cache=True)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    last_gen = None
    for _ in range(n_iter):
        last_gen = model.generate(ids, max_new_tokens=gen_len, do_sample=False, use_cache=True)
    torch.npu.synchronize()
    elapsed = time.perf_counter() - t0
    new_tokens = (last_gen.shape[1] - ids.shape[1]) * n_iter
    return new_tokens / elapsed, last_gen


def run_one(label, model, tok, ids, gen_len):
    print(f"\n=== {label} ===")
    print(f"[hbm] {torch.npu.memory_allocated()/1e9:.2f} GB")
    dt = time_prefill(model, ids)
    print(f"[prefill] {dt*1000:.1f} ms / call ({ids.shape[1]/dt:.1f} tok/s)")
    tps, gen = time_generate(model, ids, gen_len=gen_len)
    text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
    print(f"[decode]  {tps:.2f} tok/s")
    print(f"[sample]  {text[:160]!r}")
    return {
        "label": label,
        "prefill_ms": dt * 1000,
        "prefill_tps": ids.shape[1] / dt,
        "decode_tps": tps,
        "sample": text,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-len", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=512)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = Mamba2ForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float16).to("npu:0").eval()

    ids = tok(PROMPT, return_tensors="pt").input_ids
    if ids.shape[1] < args.prompt_len:
        pad = torch.full((1, args.prompt_len - ids.shape[1]),
                         tok.pad_token_id or 0, dtype=ids.dtype)
        ids = torch.cat([pad, ids], dim=1)
    else:
        ids = ids[:, :args.prompt_len]
    ids = ids.to("npu:0")
    print(f"[input] prompt_len={ids.shape[1]} gen_len={args.gen_len}")

    # Baseline
    npu_mamba2_patches.revert()
    print(f"[state] patch_applied={npu_mamba2_patches.is_applied()}")
    res_base = run_one("BASELINE", model, tok, ids, args.gen_len)

    # Patched
    npu_mamba2_patches.apply()
    print(f"[state] patch_applied={npu_mamba2_patches.is_applied()}")
    res_fused = run_one("FUSED", model, tok, ids, args.gen_len)

    # Summary
    spd = res_fused["decode_tps"] / res_base["decode_tps"]
    same = res_fused["sample"][:80] == res_base["sample"][:80]
    print("\n=== SUMMARY ===")
    print(f"baseline decode: {res_base['decode_tps']:.2f} tok/s")
    print(f"fused    decode: {res_fused['decode_tps']:.2f} tok/s")
    print(f"SPEEDUP:         {spd:.2f}x")
    print(f"baseline prefill ms: {res_base['prefill_ms']:.1f}")
    print(f"fused    prefill ms: {res_fused['prefill_ms']:.1f}")
    print(f"text first 80 chars match: {same}")

    (OUT_DIR / "result.json").write_text(json.dumps(
        {"baseline": res_base, "fused": res_fused, "speedup": spd, "text_match": same},
        indent=2,
    ))


if __name__ == "__main__":
    main()
