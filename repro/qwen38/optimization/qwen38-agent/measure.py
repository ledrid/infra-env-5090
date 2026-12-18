"""Measure both verified cases in one fresh process."""
import argparse
import json
from pathlib import Path
import time

import torch
from infinilm import _core as core
from infinilm.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file


def sync():
    for gpu in range(2):
        torch.cuda.synchronize(gpu)


class TimedEngine(InferEngine):
    def __call__(self, *args, **kwargs):
        out = super().__call__(*args, **kwargs)
        sync()
        self.timestamps.append(time.perf_counter())
        return out


def cache():
    return PagedKVCacheConfig(8, 256, max_batch_size=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    model = "/data/models/Qwen3.8-27B"
    device = core.device("nvidia")
    core.set_device(device)
    assert torch.cuda.device_count() == 2
    engine = TimedEngine(
        model, device=device, distributed_config=DistConfig(tp_size=2),
        cache_config=cache(), attention_backend="paged-attn",
        enable_graph_compiling=False,
    )
    load_model_state_dict_by_file(engine, model, dtype=engine.dtype)
    cfg = GenerationConfig(max_new_tokens=64, top_k=1, stop_on_eos=False)
    ref = json.loads(args.reference.read_text())
    assert sorted(len(x["input_ids"]) for x in ref) == [128, 1024]
    rows = []
    for case in (reversed(ref) if args.reverse else ref):
        n = len(case["input_ids"])
        ids = core.from_list([case["input_ids"]], dtype=core.int64)
        for repeat in range(4):
            engine.reset_cache(cache())
            engine.timestamps = []
            sync()
            start = time.perf_counter()
            outputs = engine.generate(ids, cfg)
            sync()
            end = time.perf_counter()
            ids_out = [int(x.to_numpy().reshape(-1)[0]) for x in outputs]
            assert ids_out == case["reference_ids"], (n, repeat, "token mismatch")
            steps = engine.timestamps
            assert len(steps) == 64
            if repeat:
                rows.append({
                    "input": n, "repeat": repeat, "ttft_ms": (steps[0]-start)*1000,
                    "itl_ms": [(b-a)*1000 for a,b in zip(steps,steps[1:])],
                    "total_ms": (end-start)*1000, "output_ids": ids_out,
                })
        print(f"CASE_OK {n}", flush=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
