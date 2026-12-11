"""Equal-length offline batches on BW. Separate from serving concurrency.

Every shape passes Transformers eager logit and greedy-token checks before
measurements. Engine precision follows the runtime model configuration.
"""
import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from infinilm import _core as core
from infinilm.cache import StaticKVCacheConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file

ROOT = Path(os.environ.get('INFINILM_WORK_ROOT','/root/private_data/infinilm-work'))
MODEL = ROOT / 'models/Qwen3-14B-FP32'
RESULT_ROOT = ROOT / 'results/qwen3-14b-performance'
BASE_TEXT = '大语言模型推理分为预填充和逐个生成两个阶段。我们希望测量延迟并保持计算结果正确。'

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def make_cache(batch, length, output):
    minimum = int(os.environ.get('INFINILM_CACHE_MIN_LENGTH','1024'))
    assert minimum >= 256 and minimum % 256 == 0
    capacity = max(minimum, ((length + output + 255) // 256) * 256)
    return StaticKVCacheConfig(max_batch_size=batch, max_cache_len=capacity), capacity

class TimedEngine(InferEngine):
    def __call__(self, *args, **kwargs):
        result = super().__call__(*args, **kwargs)
        sync_engine(self)
        if self.record_times:
            self.completions.append(time.perf_counter())
        return result

def sync_engine(engine):
    """Wait for all participating HIP devices, including non-default TP ranks."""
    for device_id in engine.distributed_config.tp_device_ids:
        torch.cuda.synchronize(int(device_id))

def make_ids(tokenizer, batch, length):
    base = tokenizer.encode(BASE_TEXT, add_special_tokens=False)
    rows = []
    for index in range(batch):
        prefix = [] if index == 0 else tokenizer.encode(f'序列编号 {index}。', add_special_tokens=False)
        row = (prefix + base * ((length + len(base) - 1) // len(base)))[:length]
        assert len(row) == length
        rows.append(row)
    assert len({tuple(row) for row in rows}) == batch, 'Batch rows must have distinct inputs'
    return rows

def generate(engine, rows, count):
    batch, length = len(rows), len(rows[0])
    config, capacity = make_cache(batch, length, count)
    engine.reset_cache(config)
    inputs = core.from_list(rows, dtype=core.int64)
    sync_engine(engine)
    engine.completions = []
    engine.record_times = True
    start = time.perf_counter()
    try:
        output = engine.generate(inputs, GenerationConfig(max_new_tokens=count, top_k=1, top_p=1.0, stop_on_eos=False))
        sync_engine(engine)
        end = time.perf_counter()
    finally:
        engine.record_times = False
    assert len(output) == count and len(engine.completions) == count
    tokens = np.stack([token.to_numpy().reshape(batch) for token in output], axis=1).tolist()
    points = [start] + engine.completions
    latency = [(points[i + 1] - points[i]) * 1000 for i in range(count)]
    decode_s = engine.completions[-1] - engine.completions[0]
    return {'output_token_ids': tokens, 'cache_max_len': capacity,
            'ttft_ms': latency[0], 'decode_itl_ms': latency[1:],
            'mean_decode_itl_ms': statistics.mean(latency[1:]),
            'decode_total_tokens_per_second': batch * (count - 1) / decode_s,
            'decode_per_sequence_tokens_per_second': (count - 1) / decode_s,
            'total_ms': (end - start) * 1000,
            'generation_total_tokens_per_second': batch * count / (end - start)}

def prefill_logits(engine, rows, output):
    batch, length = len(rows), len(rows[0])
    config, _ = make_cache(batch, length, output)
    engine.reset_cache(config)
    result = engine.forward_raw(core.from_list(rows, dtype=core.int64),
        position_ids=core.from_list([list(range(length)) for _ in rows], dtype=core.int64),
        past_kv_lengths=core.from_list([0] * batch, dtype=core.int32),
        total_kv_lengths=core.from_list([length] * batch, dtype=core.int32),
        input_offsets=core.from_list([length * i for i in range(batch + 1)], dtype=core.int32),
        cu_seqlens=core.from_list([length * i for i in range(batch + 1)], dtype=core.int32),
        sample_all_positions=False, top_k=1)
    logits = result['logits']
    shape = list(logits.shape)
    assert len(shape) == 3 and shape[0] == batch, shape
    # Static multi-row prefill currently returns all positions. Select the last
    # position on device so validation doesn't copy the full B*L*vocabulary.
    last_logits = logits.narrow(1, shape[1] - 1, 1).contiguous()
    sync_engine(engine)
    return last_logits.to_numpy().astype(np.float32).reshape(batch, -1), shape

def reference_outputs(reference, rows, check_tokens):
    with torch.inference_mode():
        ids = torch.tensor(rows, dtype=torch.long, device='cuda')
        result = reference(ids, use_cache=True, logits_to_keep=1)
        expected = result.logits[:, -1].float().cpu().numpy()
        ref_tokens = []
        for step in range(check_tokens):
            token = result.logits[:, -1].argmax(-1, keepdim=True)
            ref_tokens.append(token.squeeze(-1).cpu().tolist())
            if step + 1 < check_tokens:
                result = reference(token, past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1)
        del result
    return expected, np.asarray(ref_tokens).T.tolist()

def check_case(engine, reference, rows, output, check_tokens, reference_data=None, max_absolute_error=0.25, max_relative_l2=0.01):
    batch = len(rows)
    expected, ref_tokens = reference_data if reference_data is not None else reference_outputs(reference, rows, check_tokens)
    actual, logits_shape = prefill_logits(engine, rows, max(output, check_tokens))
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    difference = actual - expected
    errors = np.max(np.abs(difference), axis=1)
    relatives = np.linalg.norm(difference, axis=1) / np.maximum(np.linalg.norm(expected, axis=1), 1e-10)
    generated = generate(engine, rows, check_tokens)['output_token_ids']
    checks = []
    for index in range(batch):
        checks.append({'row': index, 'max_absolute_error': float(errors[index]),
                       'relative_l2_error': float(relatives[index]),
                       'reference_token_ids': ref_tokens[index], 'infinilm_token_ids': generated[index],
                       'greedy_exact_match': generated[index] == ref_tokens[index],
                       'passed': bool(np.isfinite(actual[index]).all() and errors[index] <= max_absolute_error
                                      and relatives[index] <= max_relative_l2 and generated[index] == ref_tokens[index])})
    return {'passed': all(c['passed'] for c in checks), 'returned_prefill_logits_shape': logits_shape, 'rows': checks}

def main():
    global MODEL, RESULT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--results-root', type=Path, default=RESULT_ROOT)
    parser.add_argument('--model-manifest', type=Path)
    parser.add_argument('--reference-dtype', choices=['float16', 'bfloat16', 'float32'], default='float16')
    parser.add_argument('--backend', choices=['hygon', 'nvidia'], default='hygon')
    parser.add_argument('--reference-max-memory-gib', type=int,
                        help='Shard the reference over visible GPUs with this memory cap per GPU')
    parser.add_argument('--reference-device-map',type=Path,help='Explicit Accelerate device map JSON for the reference only')
    parser.add_argument('--max-absolute-error',type=float,default=0.25)
    parser.add_argument('--max-relative-l2',type=float,default=0.01)
    parser.add_argument('--tp', type=int, default=1, help='Same-node tensor parallel device count')
    parser.add_argument('--suite', choices=['staged', 'grid'], default='staged')
    parser.add_argument('--input-lengths', nargs='+', type=int, default=[128, 512, 1024, 2048, 4096])
    parser.add_argument('--batch-sizes', nargs='+', type=int, default=[1, 2, 4, 8])
    parser.add_argument('--batch-input-length', type=int, default=512)
    parser.add_argument('--cases', nargs='+', help='Explicit batch:input shapes, e.g. 1:2048 4:512')
    parser.add_argument('--output-tokens', type=int, default=32)
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--check-tokens', type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.max_absolute_error <= 0.25 or not 0 < args.max_relative_l2 <= 0.01:
        parser.error('Correctness thresholds must be positive and may only tighten the defaults')
    if args.tp < 1 or args.tp > torch.cuda.device_count():
        parser.error('--tp must fit the number of visible devices')
    default_model = MODEL
    MODEL = args.model
    RESULT_ROOT = args.results_root
    manifest_path = args.model_manifest or MODEL / 'model-manifest.json'
    if not manifest_path.exists() and MODEL == default_model:
        manifest_path = ROOT / 'results/qwen-practice/model-manifest.json'
    if not manifest_path.exists():
        parser.error('Provide a verified --model-manifest for this model')
    if args.warmups < 1 or args.repeats < 1 or args.output_tokens < 2 or args.check_tokens < 2:
        parser.error('warmups/repeats must be positive; output/check tokens must be >=2')
    if args.cases:
        try:
            cases = [tuple(map(int, case.split(':'))) for case in args.cases]
            assert all(len(case) == 2 for case in cases)
        except (ValueError, AssertionError):
            parser.error('--cases must use batch:input')
    elif args.suite == 'grid':
        cases = [(batch, length) for length in args.input_lengths for batch in args.batch_sizes]
    else:
        cases = [(1, length) for length in args.input_lengths]
        cases += [(batch, args.batch_input_length) for batch in args.batch_sizes]
        cases += [(batch, 2048) for batch in args.batch_sizes if 1 < batch <= 4]
    cases = list(dict.fromkeys(cases))
    model_config = json.loads((MODEL / 'config.json').read_text())
    runtime_dtype = model_config.get('torch_dtype') or model_config.get('dtype')
    if runtime_dtype not in ['float16', 'bfloat16', 'float32']:
        parser.error('Unsupported model dtype')
    if args.reference_max_memory_gib is not None and args.reference_max_memory_gib < 1:
        parser.error('Reference memory cap must be positive')
    for batch, length in cases:
        if batch < 1 or length < 2 or length + max(args.output_tokens, args.check_tokens) > model_config['max_position_embeddings']:
            parser.error(f'Invalid shape or context overflow: {batch}:{length}')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    dest = RESULT_ROOT / run_id
    dest.mkdir(parents=True, exist_ok=False)
    (dest / 'status').write_text('RUNNING\n')
    (RESULT_ROOT / 'latest-run.txt').write_text(str(dest) + '\n')
    metadata = {'run_id': run_id, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'practice_only': True, 'args': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, 'cases': [{'batch_size': b, 'input_tokens_per_sequence': n} for b, n in cases],
        'model': str(MODEL), 'device': torch.cuda.get_device_name(0), 'backend': args.backend,
        'dtype': runtime_dtype, 'cache': 'static', 'tp': args.tp, 'device_ids': list(range(args.tp)), 'graph': False,
        'reference': 'Transformers eager ' + args.reference_dtype,
        'reference_tf32_allowed': False if args.reference_dtype == 'float32' else None,
        'nvidia_tf32_override':os.environ.get('NVIDIA_TF32_OVERRIDE'),
        'workload': 'offline synchronous equal-length batches, distinct rows, fixed output length, EOS ignored; synthetic repeated text',
        'timing': 'InferEngine.generate wall time, all participating HIP devices synchronized each token; includes dispatch/metadata/sampling; excludes load/tokenize/cache-reset/detokenize',
        'decode_total_tokens_per_second': 'batch*(output_tokens-1)/(last_completion-first_completion)',
        'decode_per_sequence_tokens_per_second': '(output_tokens-1)/(last_completion-first_completion)',
        'thresholds': {'last_position_logits_max_abs': args.max_absolute_error, 'relative_l2': args.max_relative_l2, 'greedy_exact_tokens': args.check_tokens},
        'cache_min_length':int(os.environ.get('INFINILM_CACHE_MIN_LENGTH','1024')),
        'memory': 'Device-wide free-memory changes around engine construction/loading are recorded separately; not exact native allocator accounting',
        'packages': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'InfiniLM']}}
    save(dest / 'config.json', metadata)
    for source, name in [(Path(__file__), 'benchmark_qwen_sweep.py'),
                         (ROOT / 'environment.json', 'environment.json'),
                         (ROOT / 'source-versions.json', 'source-versions.json'),
                         (ROOT / ('ops-bw.json' if args.backend == 'hygon' else 'ops-nvidia.json'), 'ops-config.json'),
                         (ROOT / 'patches/infinirt-hygon-type-aliases.patch', 'infinirt-hygon-type-aliases.patch'),
                         (manifest_path, 'model-manifest.json')]:
        if source.exists():shutil.copy2(source, dest / name)
    metadata['harness_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save(dest / 'config.json', metadata)
    print('RUN_DIRECTORY', dest, flush=True)
    correctness = []
    summaries = []
    try:
        torch.set_num_threads(8)
        if args.reference_dtype == 'float32':
            torch.backends.cuda.matmul.allow_tf32 = False
        core.set_device(core.device(args.backend))
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        # Compute CPU copies of reference outputs first, then release the GPU
        # reference model. This allows an 8B FP32 engine on one 64GB device.
        reference_options = {}
        if args.reference_device_map:
            device_map=json.loads(args.reference_device_map.read_text())
            if not isinstance(device_map,dict) or not device_map or any(type(v) is not int or not 0 <= v < torch.cuda.device_count() for v in device_map.values()):
                raise ValueError('Reference device map must assign modules to visible GPU IDs')
            reference_options={'device_map':device_map}
            shutil.copy2(args.reference_device_map,dest/'reference-device-map.json')
        elif args.reference_max_memory_gib:
            reference_options = {'device_map':'auto', 'max_memory':
                {**{i:f'{args.reference_max_memory_gib}GiB' for i in range(torch.cuda.device_count())},'cpu':'16GiB'}}
        reference = AutoModelForCausalLM.from_pretrained(str(MODEL), torch_dtype=getattr(torch, args.reference_dtype),
            attn_implementation='eager', local_files_only=True, **reference_options)
        if not reference_options:reference = reference.to('cuda')
        reference.eval()
        torch.cuda.empty_cache()
        metadata['reference_device_map'] = {str(k):str(v) for k,v in getattr(reference,'hf_device_map',{}).items()}
        save(dest / 'config.json', metadata)
        goldens = {}
        for batch, length in cases:
            print(f'REFERENCE batch={batch} input={length}', flush=True)
            rows = make_ids(tokenizer, batch, length)
            save(dest / f'inputs-b{batch}-i{length}.json', rows)
            goldens[(batch, length)] = reference_outputs(reference, rows, args.check_tokens)
        del reference
        gc.collect()
        torch.cuda.empty_cache()
        memory_before = [torch.cuda.mem_get_info(i)[0] for i in range(args.tp)]
        engine = TimedEngine(str(MODEL), device=core.device(args.backend), distributed_config=DistConfig(tp_size=args.tp), cache_config=make_cache(1, 128, 32)[0])
        engine.record_times = False
        assert engine.dtype == getattr(core, runtime_dtype)
        load_model_state_dict_by_file(engine, str(MODEL), dtype=engine.dtype)
        sync_engine(engine)
        save(dest / 'memory.json', {'note': 'Whole-device memory delta includes weights, cache and runtime overhead; not a peak measurement',
            'devices': [{'id': i, 'total_bytes': torch.cuda.get_device_properties(i).total_memory,
                         'free_before_load': memory_before[i], 'free_after_load': torch.cuda.mem_get_info(i)[0]}
                        for i in range(args.tp)]})
        for batch, length in cases:
            print(f'CHECK batch={batch} input={length}', flush=True)
            rows = make_ids(tokenizer, batch, length)
            save(dest / f'inputs-b{batch}-i{length}.json', rows)
            check = check_case(engine, None, rows, args.output_tokens, args.check_tokens, reference_data=goldens[(batch, length)],
                max_absolute_error=args.max_absolute_error,max_relative_l2=args.max_relative_l2)
            check.update({'batch_size': batch, 'input_tokens_per_sequence': length})
            correctness.append(check)
            save(dest / 'correctness.json', {'checks': correctness, 'passed': all(c['passed'] for c in correctness), 'reference_dtype': args.reference_dtype, 'engine_dtype': runtime_dtype})
            print('CORRECTNESS', json.dumps(check), flush=True)
            assert check['passed'], f'Correctness gate failed for batch={batch}, input={length}'
        for batch, length in cases:
            print(f'MEASURE batch={batch} input={length} output={args.output_tokens}', flush=True)
            rows = make_ids(tokenizer, batch, length)
            for _ in range(args.warmups):
                generate(engine, rows, args.output_tokens)
            runs = [generate(engine, rows, args.output_tokens) for _ in range(args.repeats)]
            deterministic = all(r['output_token_ids'] == runs[0]['output_token_ids'] for r in runs)
            assert deterministic, 'Greedy output changed between repeats'
            row = {'batch_size': batch, 'input_tokens_per_sequence': length,
                   'output_tokens_per_sequence': args.output_tokens, 'warmups': args.warmups,
                   'repeats': args.repeats, 'cache_max_len': runs[0]['cache_max_len'], 'deterministic': deterministic}
            for metric in ['ttft_ms', 'mean_decode_itl_ms', 'decode_total_tokens_per_second',
                           'decode_per_sequence_tokens_per_second', 'generation_total_tokens_per_second', 'total_ms']:
                values = [r[metric] for r in runs]
                for suffix, function in [('median', statistics.median), ('min', min), ('max', max)]:
                    row[metric + '_' + suffix] = function(values)
            save(dest / f'raw-b{batch}-i{length}-o{args.output_tokens}.json', {'runs': runs, 'summary': row})
            summaries.append(row)
            save(dest / 'summary.json', {'metadata': metadata, 'cases': summaries})
            with (dest / 'summary.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(summaries)
            print('RESULT', json.dumps(row), flush=True)
        (dest / 'status').write_text('COMPLETE\n')
        (RESULT_ROOT / 'latest-successful-run.txt').write_text(str(dest) + '\n')
        print('QWEN_SWEEP_COMPLETE', dest, flush=True)
    except BaseException as error:
        save(dest / 'error.json', {'type': type(error).__name__, 'error': str(error)})
        (dest / 'status').write_text('FAILED\n')
        raise

if __name__ == '__main__':
    main()
