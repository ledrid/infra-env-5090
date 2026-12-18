"""Load the verified AWQ checkpoint on RTX 5090 through InfiniLM."""
import argparse
import json
from pathlib import Path

import torch
from infinilm import _core as core
from infinilm.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tp", type=int, choices=(1, 2), required=True)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    quant = config["quantization_config"]
    assert config["model_type"] == "qwen3_5"
    assert quant["quant_method"] == "awq" and quant["bits"] == 4
    assert quant["version"].lower() == "gemm" and quant["group_size"] == 128
    assert torch.cuda.device_count() >= args.tp
    names = [torch.cuda.get_device_name(i) for i in range(args.tp)]
    assert all("RTX 5090" in name for name in names), names
    device = core.device("nvidia")
    core.set_device(device)
    def cache():
        return PagedKVCacheConfig(8, 256, max_batch_size=1)
    engine = InferEngine(
        str(args.model), device=device, distributed_config=DistConfig(tp_size=args.tp),
        cache_config=cache(), attention_backend="paged-attn", enable_graph_compiling=False,
    )
    load_model_state_dict_by_file(engine, str(args.model), dtype=engine.dtype)
    for i in range(args.tp):
        torch.cuda.synchronize(i)
    print("NVIDIA_W4_WEIGHTS_LOADED", engine.dtype, flush=True)
    cases = {}
    for n in (128, 1024):
        engine.reset_cache(cache())
        ids = core.from_list([[100 + i % 32 for i in range(n)]], dtype=core.int64)
        result = engine.generate(ids, GenerationConfig(max_new_tokens=16, top_k=1, stop_on_eos=False))
        for i in range(args.tp):
            torch.cuda.synchronize(i)
        tokens = [int(t.to_numpy().reshape(-1)[0]) for t in result]
        assert len(tokens) == 16
        cases[str(n)] = tokens
        print(f"NVIDIA_W4_CASE_OK input={n} output={len(tokens)}", flush=True)
    report = {"tp": args.tp, "dtype": str(engine.dtype), "quantization": quant["quant_method"],
              "weight_bits": 4, "cases": cases}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.compare:
        expected = json.loads(args.compare.read_text())
        for n, tokens in cases.items():
            assert tokens == expected["cases"][n], (n, expected["cases"][n], tokens)
        print("NVIDIA_W4_TP_TOKEN_MATCH", flush=True)


if __name__ == "__main__":
    main()
