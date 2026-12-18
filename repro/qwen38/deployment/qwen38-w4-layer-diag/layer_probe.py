"""Save last-token layer outputs for the three full-prefix probes."""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("backend", choices=("reference", "infinilm"))
p.add_argument("model")
p.add_argument("reference_run", type=Path)
p.add_argument("out", type=Path)
args = p.parse_args()
case = next(x for x in json.loads((args.reference_run / "awq-reference.json").read_text())
            if len(x["input_ids"]) == 1024)
prefixes = {n: case["input_ids"] + case["tokens"][:n-1024] for n in (1030, 1031, 1038)}

if args.backend == "reference":
    import torch
    from reference_awq import load_model
    model = load_model(Path(args.model))
    device = model.get_input_embeddings().weight.device
    layers = model.model.language_model.layers
    assert len(layers) == 64
    rows = {}
    def hook(index):
        def put(_module, _args, output):
            z = output if isinstance(output, torch.Tensor) else output[0]
            assert z.ndim == 3 and z.shape[0] == 1
            rows[index] = z[0, -1].detach().float().cpu().numpy()
        return put
    hooks = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    try:
        with torch.inference_mode():
            for n, ids in prefixes.items():
                rows.clear()
                model(input_ids=torch.tensor([ids], device=device), use_cache=False,
                      return_dict=True, logits_to_keep=1)
                assert len(rows) == len(layers)
                np.save(args.out / f"reference-{n}.npy", np.stack([rows[i] for i in range(len(layers))]))
                print(f"REFERENCE_LAYER_ROWS_OK prefix={n}", flush=True)
    finally:
        for handle in hooks:
            handle.remove()
else:
    from compare_w4 import CompareEngine, cache, core, DistConfig, GenerationConfig
    from compare_w4 import load_model_state_dict_by_file
    device = core.device("nvidia")
    core.set_device(device)
    engine = CompareEngine(
        args.model, device=device, distributed_config=DistConfig(tp_size=2),
        cache_config=cache(), attention_backend="paged-attn", enable_graph_compiling=False,
    )
    load_model_state_dict_by_file(engine, args.model, dtype=engine.dtype)
    for n, ids in prefixes.items():
        engine.reset_cache(cache())
        engine.generate(core.from_list([ids], dtype=core.int64),
                        GenerationConfig(max_new_tokens=1, top_k=1, stop_on_eos=False))
        result = []
        for i in range(64):
            mlp = np.fromfile(args.out / f"{n}-{i}-mlp.f16", dtype="<f2")
            res = np.fromfile(args.out / f"{n}-{i}-residual.f16", dtype="<f2")
            assert mlp.shape == res.shape == (5120,)
            result.append((mlp.astype(np.float32) + res.astype(np.float32)).astype(np.float16).astype(np.float32))
        actual = np.stack(result)
        ref = np.load(args.out / f"reference-{n}.npy")
        assert ref.shape == actual.shape and np.isfinite(actual).all() and np.isfinite(ref).all()
        rows = []
        for i,(expected, observed) in enumerate(zip(ref, actual)):
            diff = observed - expected
            relative = float(np.linalg.norm(diff) / max(float(np.linalg.norm(expected)), 1e-12))
            rows.append({"layer_0_based": i, "relative_l2": relative,
                         "max_abs": float(np.abs(diff).max())})
        np.save(args.out / f"infinilm-{n}.npy", actual)
        (args.out / f"layer-errors-{n}.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(f"INFINILM_LAYER_ROWS_OK prefix={n}", flush=True)
