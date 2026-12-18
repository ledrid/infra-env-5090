"""AWQ GEMM reference: CPU unpack then ordinary Transformers FP16 inference."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
from accelerate import dispatch_model, infer_auto_device_map, init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForImageTextToText


def unpack(words):
    # GEMM layout stores even output channels first, then odd channels.
    shifts = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], dtype=torch.int32) * 4
    return ((words.unsqueeze(-1) >> shifts) & 15).flatten(-2)


def dense(get, stem, group):
    q = get(stem + ".qweight")
    zeros = unpack(get(stem + ".qzeros"))
    scales = get(stem + ".scales")
    k, packed_n = q.shape
    n = packed_n * 8
    assert k % group == 0 and zeros.shape == scales.shape == (k // group, n)
    # Emit [N,K] directly and cap temporary CPU tensors to a few groups.
    out = torch.empty((n, k), dtype=torch.float16)
    for start in range(0, k, 4 * group):
        end = min(start + 4 * group, k)
        ids = torch.arange(start, end) // group
        block = (unpack(q[start:end]) - zeros[ids]).float()
        block.mul_(scales[ids].float())
        out[:, start:end].copy_(block.T)
    return out


def last_device(device_map, name):
    keys = [p for p in device_map if not p or name == p or name.startswith(p + ".")]
    return device_map[max(keys, key=len)]


def load_model(root):
    raw = json.loads((root / "config.json").read_text())
    q = raw["quantization_config"]
    assert q["quant_method"] == "awq" and q["bits"] == 4 and q["version"].lower() == "gemm"
    cfg = AutoConfig.from_pretrained(root, local_files_only=True)
    for config in (cfg, cfg.text_config):
        if hasattr(config, "quantization_config"):
            delattr(config, "quantization_config")
        config.dtype = torch.float16
    cfg.use_cache = True
    with init_empty_weights(include_buffers=False):
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.float16)
    device_map = infer_auto_device_map(
        model, max_memory={0: "29GiB", 1: "29GiB"}, dtype=torch.float16,
        no_split_module_classes=getattr(model, "_no_split_modules", None),
    )
    assert all(d in (0, 1) for d in device_map.values()), device_map
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    parameters = list(model.named_parameters())
    count = 0
    with ExitStack() as stack:
        shards = {f: stack.enter_context(safe_open(root / f, framework="pt", device="cpu"))
                  for f in set(index.values())}
        def get(name):
            return shards[index[name]].get_tensor(name)

        for name, param in parameters:
            stem = name.removesuffix(".weight")
            if name.endswith(".weight") and stem + ".qweight" in index:
                value = dense(get, stem, q["group_size"])
                count += 1
            elif name in index:
                value = get(name)
            else:
                raise KeyError(f"Missing model parameter: {name}")
            assert value.shape == param.shape, (name, value.shape, param.shape)
            set_module_tensor_to_device(model, name, last_device(device_map, name),
                                        value=value, dtype=torch.float16)
    assert count > 0
    assert all(not p.is_meta for p in model.parameters())
    print(f"INDEPENDENT_AWQ_LOADED quantized_linears={count}", flush=True)
    return dispatch_model(model.eval(), device_map=device_map)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    model = load_model(args.model)
    device = model.get_input_embeddings().weight.device
    cases = []
    with torch.inference_mode():
        for case in json.loads(args.inputs.read_text()):
            ids = torch.tensor([case["input_ids"]], device=device)
            data = model(input_ids=ids, use_cache=True, return_dict=True, logits_to_keep=1)
            logits, tokens = [], []
            for step in range(16):
                row = data.logits[0, -1].float()
                token = int(row.argmax().item())
                tokens.append(token)
                logits.append(row.cpu().numpy())
                if step != 15:
                    data = model(input_ids=torch.tensor([[token]], device=device),
                                 past_key_values=data.past_key_values, use_cache=True,
                                 return_dict=True, logits_to_keep=1)
            n = ids.shape[1]
            np.save(args.out / f"reference-{n}.npy", np.stack(logits))
            cases.append({"input_ids": case["input_ids"], "tokens": tokens})
            print(f"AWQ_REFERENCE_OK input={n} output={len(tokens)}", flush=True)
    (args.out / "awq-reference.json").write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    main()
