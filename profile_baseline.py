"""Aggregate per-op time on Mamba-2 decode path. Prints a sorted table.

Run:
    ASCEND_RT_VISIBLE_DEVICES=1 python3 profile_baseline.py
"""
import json
from pathlib import Path
import torch
import torch_npu  # noqa: F401
from torch_npu.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler
from transformers import AutoTokenizer, Mamba2ForCausalLM


MODEL_DIR = "/data/triton_ops_work/mamba2-2.7b"
OUT = Path("/data/triton_ops_work/mamba2-2.7b-fusion/baseline")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = Mamba2ForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float16).to("npu:0").eval()
    ids = tok("The history of computing began with mechanical calculators",
              return_tensors="pt").input_ids.to("npu:0")

    # warmup
    with torch.no_grad():
        for _ in range(2):
            _ = model.generate(ids, max_new_tokens=16, do_sample=False, use_cache=True)
    torch.npu.synchronize()

    # profile a fixed-length decode run; small gen_len to keep trace readable
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        schedule=schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=tensorboard_trace_handler(str(OUT / "prof_top")),
        record_shapes=False,
        with_stack=False,
    ) as prof:
        with torch.no_grad():
            _ = model.generate(ids, max_new_tokens=32, do_sample=False, use_cache=True)
        prof.step()
    torch.npu.synchronize()

    # key_averages by op name, sorted by self device time (NPU)
    print("\n=== TOP 30 OPS by self NPU time ===")
    table = prof.key_averages().table(
        sort_by="self_device_time_total", row_limit=30,
    )
    print(table)
    (OUT / "op_table.txt").write_text(table)


if __name__ == "__main__":
    main()
