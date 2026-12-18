"""Run InfiniLM on the exact prefix used by the independent AWQ reference."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import _infinilm
from infinilm import _core as core
from infinilm.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file


class CompareEngine(InferEngine):
    reference_tokens = None

    def __call__(self, *args, **kwargs):
        if self.reference_tokens is None:
            return super().__call__(*args, **kwargs)
        call = self._build_input(*args, **kwargs)
        result = _infinilm.InferEngine.forward(self, call)
        logits = core.Tensor(result.logits).to_numpy()
        self.logits.append(logits.reshape(-1, logits.shape[-1])[-1].astype(np.float32))
        # Feed the reference token so errors are compared at identical prefixes.
        token = self.reference_tokens[len(self.logits)-1]
        ids = core.Tensor(result.output_ids)
        return core.from_list(np.full(ids.shape, token, dtype=np.int64).tolist(), dtype=core.int64)


def cache():
    return PagedKVCacheConfig(8, 256, max_batch_size=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("work", type=Path)
    args = p.parse_args()
    device = core.device("nvidia")
    core.set_device(device)
    engine = CompareEngine(
        args.model, device=device, distributed_config=DistConfig(tp_size=2),
        cache_config=cache(), attention_backend="paged-attn", enable_graph_compiling=False,
    )
    load_model_state_dict_by_file(engine, args.model, dtype=engine.dtype)
    cfg = GenerationConfig(max_new_tokens=16, stop_on_eos=False, top_k=1)
    results = []
    for case in json.loads((args.work / "awq-reference.json").read_text()):
        n = len(case["input_ids"])
        ref = np.load(args.work / f"reference-{n}.npy")
        ids = core.from_list([case["input_ids"]], dtype=core.int64)
        engine.reset_cache(cache())
        actual = engine.generate(ids, cfg)
        tokens = [int(x.to_numpy().reshape(-1)[0]) for x in actual]
        engine.reset_cache(cache())
        engine.logits = []
        engine.reference_tokens = case["tokens"]
        try:
            engine.generate(ids, cfg)
        finally:
            engine.reference_tokens = None
        logits = np.stack(engine.logits)
        assert ref.shape == logits.shape and np.isfinite(logits).all() and np.isfinite(ref).all()
        np.save(args.work / f"infinilm-{n}.npy", logits)
        delta = logits - ref
        first = next((i for i, (a, b) in enumerate(zip(tokens,case["tokens"]),1) if a != b), None)
        result = {"input_tokens": n, "generated_tokens": tokens, "reference_tokens": case["tokens"],
                  "exact_match": tokens == case["tokens"], "first_diff_1_based": first,
                  "prefill_max_abs": float(np.max(np.abs(delta[0]))),
                  "prefill_relative_l2": float(np.linalg.norm(delta[0]) / np.linalg.norm(ref[0])),
                  "all_steps_max_abs": float(np.max(np.abs(delta))),
                  "teacher_forced_top1_matches": int(np.sum(logits.argmax(-1) == ref.argmax(-1)))}
        print(json.dumps(result, ensure_ascii=False), flush=True)
        results.append(result)
    (args.work / "w4-compare.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
