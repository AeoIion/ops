"""Mamba-2 2.7B baseline benchmark on Ascend NPU.

Measures:
  - Prefill latency (batch=1, prompt_len=512)
  - Decode tok/s (gen_len=128)
  - Per-op time share via torch_npu.profiler

Run:
    ASCEND_RT_VISIBLE_DEVICES=1 python3 bench_baseline.py
"""
import argparse, json, os, time
from pathlib import Path

import torch
import torch_npu  # noqa: F401  (registers npu device)
from transformers import AutoTokenizer, Mamba2ForCausalLM


MODEL_DIR = "/data/triton_ops_work/mamba2-2.7b"
OUT_DIR = Path("/data/triton_ops_work/mamba2-2.7b-fusion/baseline")
PROMPT = (
    "The history of computing began with mechanical calculators, evolved through "
    "vacuum tubes and transistors, and now encompasses massively parallel "
    "accelerators. In the age of large language models, "
)


def load_model(dtype):
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = Mamba2ForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=dtype)
    model = model.to("npu:0").eval()
    return tok, model


@torch.no_grad()
def measure_prefill(model, input_ids, n_warmup=3, n_iter=10):
    for _ in range(n_warmup):
        _ = model(input_ids=input_ids, use_cache=True)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        out = model(input_ids=input_ids, use_cache=True)
    torch.npu.synchronize()
    dt = (time.perf_counter() - t0) / n_iter
    return dt, out.cache_params


@torch.no_grad()
def measure_decode(model, input_ids, cache_params, gen_len=128, n_warmup=2, n_iter=3):
    # warmup full generations
    for _ in range(n_warmup):
        _ = model.generate(
            input_ids, max_new_tokens=gen_len, do_sample=False,
            cache_params=None, use_cache=True,
        )
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        gen = model.generate(
            input_ids, max_new_tokens=gen_len, do_sample=False,
            cache_params=None, use_cache=True,
        )
    torch.npu.synchronize()
    total = time.perf_counter() - t0
    new_toks = (gen.shape[1] - input_ids.shape[1]) * n_iter
    return new_toks / total, gen


def run_profile(model, input_ids, gen_len=32):
    from torch_npu.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        schedule=schedule(wait=0, warmup=1, active=2, repeat=1),
        on_trace_ready=tensorboard_trace_handler(str(OUT_DIR / "prof")),
        record_shapes=True,
        with_stack=False,
    ) as prof:
        for _ in range(3):
            with torch.no_grad():
                _ = model.generate(
                    input_ids, max_new_tokens=gen_len, do_sample=False, use_cache=True,
                )
            prof.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]

    print(f"[load] dir={MODEL_DIR} dtype={args.dtype}")
    tok, model = load_model(dtype)
    print(f"[load] params={sum(p.numel() for p in model.parameters())/1e9:.2f}B")
    print(f"[load] HBM allocated: {torch.npu.memory_allocated()/1e9:.2f} GB")

    # prepare prompt of fixed length
    ids = tok(PROMPT, return_tensors="pt").input_ids
    if ids.shape[1] < args.prompt_len:
        pad = torch.full((1, args.prompt_len - ids.shape[1]), tok.pad_token_id or 0, dtype=ids.dtype)
        ids = torch.cat([pad, ids], dim=1)
    else:
        ids = ids[:, :args.prompt_len]
    ids = ids.to("npu:0")

    print(f"[prefill] prompt_len={ids.shape[1]} ...")
    dt_prefill, _ = measure_prefill(model, ids)
    print(f"[prefill] {dt_prefill*1000:.1f} ms / call  ({ids.shape[1]/dt_prefill:.1f} tok/s)")

    print(f"[decode] gen_len={args.gen_len} ...")
    decode_tps, gen = measure_decode(model, ids, None, gen_len=args.gen_len)
    print(f"[decode] {decode_tps:.2f} tok/s")
    sample = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
    print(f"[decode] sample: {sample[:200]!r}")

    result = {
        "dtype": args.dtype,
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "prefill_ms": dt_prefill * 1000,
        "prefill_tps": ids.shape[1] / dt_prefill,
        "decode_tps": decode_tps,
        "hbm_gb": torch.npu.memory_allocated() / 1e9,
        "sample": sample[:200],
    }
    (OUT_DIR / f"result_{args.dtype}.json").write_text(json.dumps(result, indent=2))
    print(f"[save] -> {OUT_DIR}/result_{args.dtype}.json")

    if args.profile:
        print("[profile] running torch_npu profiler ...")
        run_profile(model, ids, gen_len=32)
        print(f"[profile] traces saved under {OUT_DIR}/prof/")


if __name__ == "__main__":
    main()
