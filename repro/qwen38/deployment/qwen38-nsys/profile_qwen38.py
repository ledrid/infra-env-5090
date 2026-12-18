"""Capture the first eight forwards of each verified 64-token workload."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from infinilm import _core as core
from infinilm.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file


def sync_devices():
    for gpu in range(2):
        torch.cuda.synchronize(gpu)


class ProfileEngine(InferEngine):
    capture_step = None

    def __call__(self, *args, **kwargs):
        step = self.capture_step
        if step is None:
            return super().__call__(*args, **kwargs)
        phase = "prefill" if step == 0 else "decode"
        with torch.cuda.nvtx.range(f"FWD|b=1|i={self.input_length}|step={step}|phase={phase}"):
            result = super().__call__(*args, **kwargs)
            sync_devices()
        self.capture_step = None if step == 7 else step + 1
        return result


def cache():
    return PagedKVCacheConfig(8, 256, max_batch_size=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    cases = json.loads(args.reference.read_text())
    assert sorted(len(case["input_ids"]) for case in cases) == [128, 1024]
    assert torch.cuda.device_count() == 2

    device = core.device("nvidia")
    core.set_device(device)
    engine = ProfileEngine(
        args.model, device=device, distributed_config=DistConfig(tp_size=2),
        cache_config=cache(), attention_backend="paged-attn",
        enable_graph_compiling=False,
    )
    load_model_state_dict_by_file(engine, args.model, dtype=engine.dtype)
    sync_devices()
    generation = GenerationConfig(max_new_tokens=64, top_k=1, stop_on_eos=False)

    def generate(ids):
        engine.reset_cache(cache())
        out = engine.generate(ids, generation)
        sync_devices()
        return [int(t.to_numpy().reshape(-1)[0]) for t in out]

    inputs = [core.from_list([case["input_ids"]], dtype=core.int64) for case in cases]
    for case, ids in zip(cases, inputs):
        assert generate(ids) == case["reference_ids"], "Warmup token mismatch"
    import _infinilm
    report = {
        "model": args.model, "dtype": str(engine.dtype), "tp": 2,
        "profile": True, "passed": False, "kv_block_size": 256,
        "generation_tokens": 64, "captured_forwards": 8,
        "extension_sha256": hashlib.sha256(Path(_infinilm.__file__).read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "cases": [],
    }
    torch.cuda.profiler.start()
    try:
        for case, ids in zip(cases, inputs):
            engine.input_length = len(case["input_ids"])
            engine.capture_step = 0
            tokens = generate(ids)
            assert engine.capture_step is None, "Fewer than eight marked forwards"
            assert tokens == case["reference_ids"], f"Token mismatch for {engine.input_length}"
            report["cases"].append({
                "batch": 1, "input_tokens": engine.input_length,
                "greedy_exact_match": True,
                "runs": [{"output_token_ids": [tokens[:8]], "full_output_token_ids": tokens}],
            })
            print(f"PROFILE_CASE_OK input={engine.input_length} captured=8 generated=64", flush=True)
    finally:
        torch.cuda.profiler.stop()
    report["passed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
