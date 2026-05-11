"""Profile the fused decode path. Same setup as profile_baseline.py but with patch applied."""
from pathlib import Path
import torch
import torch_npu  # noqa
from torch_npu.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler
from transformers import AutoTokenizer, Mamba2ForCausalLM

import npu_mamba2_patches

MODEL_DIR = "/data/triton_ops_work/mamba2-2.7b"
OUT = Path("/data/triton_ops_work/mamba2-2.7b-fusion/fused")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    npu_mamba2_patches.apply()
    print("[patch]", npu_mamba2_patches.is_applied())

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = Mamba2ForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float16).to("npu:0").eval()
    ids = tok("The history of computing began with mechanical calculators",
              return_tensors="pt").input_ids.to("npu:0")

    with torch.no_grad():
        for _ in range(2):
            _ = model.generate(ids, max_new_tokens=16, do_sample=False, use_cache=True)
    torch.npu.synchronize()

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
    print(f"[done] traces under {OUT}/prof_top/")


if __name__ == "__main__":
    main()
