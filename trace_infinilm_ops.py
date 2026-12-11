"""Record InfiniOps dispatch calls by forward phase; this is not a timing benchmark."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(os.environ.get('INFINILM_WORK_ROOT','/root/private_data/infinilm-work'))
AUTO = (1 << 64) - 1
STAGE = '[INFINILM_STAGE] '
TRACE = '[INFINI_OPS_TRACE_CALLS_DETAILED] '

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')

def marker(**data):
    os.write(2, (STAGE+json.dumps(data)+'\n').encode())

def cached_reference_tokens(model, reference_run, rows, count):
    import hashlib
    previous=json.loads((reference_run/'config.json').read_text())
    current=json.loads((model/'model-manifest.json').read_text())
    old=json.loads((reference_run/'model-manifest.json').read_text())
    batch,length=len(rows),len(rows[0])
    config=json.loads((model/'config.json').read_text())
    dtype=config.get('torch_dtype') or config.get('dtype')
    assert previous['model']==str(model) and previous['reference']=='Transformers eager '+dtype
    assert previous['dtype']==dtype
    assert old['revision']==current['revision'] and old['files']==current['files']
    assert old['runtime_config_sha256']==current['runtime_config_sha256']==hashlib.sha256((model/'config.json').read_bytes()).hexdigest()
    assert json.loads((reference_run/f'inputs-b{batch}-i{length}.json').read_text())==rows
    checks=json.loads((reference_run/'correctness.json').read_text())
    case=next(c for c in checks['checks'] if c['batch_size']==batch and c['input_tokens_per_sequence']==length)
    assert checks['passed'] and case['passed']
    tokens=[r['reference_token_ids'][:count] for r in case['rows']]
    assert all(len(row)==count for row in tokens)
    return tokens

@contextmanager
def stage(phase, step=None, **metadata):
    marker(event='begin', phase=phase, step=step, **metadata)
    try:
        yield
    except BaseException:
        marker(event='end', phase=phase, step=step, success=False)
        raise
    else:
        marker(event='end', phase=phase, step=step, success=True)

def worker(args):
    import gc
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from infinilm import _core as core
    from infinilm.infer_engine import GenerationConfig, InferEngine
    from infinilm.distributed import DistConfig
    from infinilm.modeling_utils import load_model_state_dict_by_file
    from benchmark_qwen_sweep import make_ids, make_cache, reference_outputs, sync_engine
    import hashlib
    import infinilm, _infinilm
    extension=Path(_infinilm.__file__).resolve()
    runtime_paths=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
        if 'libinfinilm_runtime.so' in line})
    save(args.run_dir/'engine-provenance.json',{'package':str(Path(infinilm.__file__).resolve()),
        'extension':str(extension),'extension_sha256':hashlib.sha256(extension.read_bytes()).hexdigest(),
        'runtimes':[{'path':p,'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in runtime_paths]})

    class TraceEngine(InferEngine):
        trace_step = 0
        def __call__(self, *positional, **kwargs):
            step = self.trace_step
            ids = kwargs.get('input_ids', positional[0] if positional else None)
            metadata = {'input_shape': list(ids.shape)}
            for name in ['past_kv_lengths', 'total_kv_lengths']:
                tensor = kwargs.get(name)
                if tensor is not None:
                    metadata[name] = tensor.to_numpy().tolist()
            with stage('prefill' if step == 0 else 'decode', step, **metadata):
                result = super().__call__(*positional, **kwargs)
                sync_engine(self)
            self.trace_step += 1
            return result

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    core.set_device(core.device(args.backend))
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    rows = make_ids(tokenizer, args.batch_size, args.input_tokens)
    save(args.run_dir/'inputs.json', rows)
    print('REFERENCE_START', flush=True)
    with stage('reference'):
        if args.reference_run:
            expected=cached_reference_tokens(args.model,args.reference_run,rows,args.output_tokens)
            save(args.run_dir/'reference-source.json',{'kind':'Cached Transformers eager same-precision golden',
                'run':str(args.reference_run),'exact_checkpoint_config_and_inputs_verified':True})
        else:
            reference = AutoModelForCausalLM.from_pretrained(str(args.model),
                torch_dtype=getattr(torch,json.loads((args.model/'config.json').read_text()).get('torch_dtype','float32')), attn_implementation='eager', local_files_only=True).to('cuda').eval()
            _, expected = reference_outputs(reference, rows, args.output_tokens)
            del reference
            gc.collect()
            torch.cuda.empty_cache()
    print('WEIGHT_LOAD_START', flush=True)
    with stage('weight_load'):
        cache, capacity = make_cache(args.batch_size, args.input_tokens, args.output_tokens)
        engine = TraceEngine(str(args.model), device=core.device(args.backend),
            distributed_config=DistConfig(tp_size=args.tp),cache_config=cache, enable_graph_compiling=False)
        load_model_state_dict_by_file(engine, str(args.model), dtype=engine.dtype)
        sync_engine(engine)
    print('GENERATION_START', flush=True)
    if args.warmups:
        with stage('warmup'):
            saved=os.dup(2)
            try:
                with open(os.devnull,'w') as null:os.dup2(null.fileno(),2)
                for _ in range(args.warmups):
                    engine.trace_step=0
                    engine.reset_cache(cache)
                    engine.generate(core.from_list(rows,dtype=core.int64),GenerationConfig(max_new_tokens=args.output_tokens,top_k=1,top_p=1.0,stop_on_eos=False))
                    sync_engine(engine)
            finally:
                os.dup2(saved,2)
                os.close(saved)
        engine.trace_step=0
        engine.reset_cache(cache)
    with stage('generation_setup'):
        inputs = core.from_list(rows, dtype=core.int64)
        sync_engine(engine)
    output = engine.generate(inputs, GenerationConfig(max_new_tokens=args.output_tokens,
        top_k=1, top_p=1.0, stop_on_eos=False))
    sync_engine(engine)
    actual = np.stack([token.to_numpy().reshape(args.batch_size) for token in output], axis=1).tolist()
    check = {'greedy_exact_match': actual == expected, 'output_token_ids': actual,
        'reference_token_ids': expected, 'forward_calls': engine.trace_step,
        'cache_capacity': capacity, 'reference': 'Transformers eager '+json.loads((args.model/'config.json').read_text()).get('torch_dtype','float32'),
        'decoded': [tokenizer.decode(row) for row in actual]}
    save(args.run_dir/'correctness.json', check)
    assert check['greedy_exact_match'], 'Greedy tokens differ from same-precision reference'
    assert engine.trace_step == args.output_tokens
    print('GENERATION_AND_REFERENCE_CHECK_PASSED', flush=True)

def summarize(dest, catalog):
    lookup = {row['cpp_name']: row for row in catalog['operators']}
    calls, stages, errors = [], [], []
    current = None
    for number, line in enumerate((dest/'raw_stderr.log').open(errors='replace'), 1):
        if line.startswith(STAGE):
            event = json.loads(line[len(STAGE):])
            stages.append(event)
            if event['event'] == 'begin':
                if current is not None: errors.append(f'nested stage line {number}')
                current = event
            else:
                if current is None or (event['phase'],event['step']) != (current['phase'],current['step']):
                    errors.append(f'stage mismatch line {number}')
                current = None
        elif line.startswith(TRACE):
            row = json.loads(line[len(TRACE):])
            row['phase'] = current['phase'] if current else 'outside_forward'
            row['step'] = current['step'] if current else None
            row['raw_line'] = number
            row['requested_implementation'] = row.pop('implementation')
            info = lookup.get(row['operator_name'], {})
            row['api_name'] = info.get('name')
            row['public_api_only'] = info.get('public_api_only')
            requested = row['requested_implementation']
            devices = {tensor['device'] for tensor in row['tensors']}
            device = next(iter(devices)) if len(devices) == 1 else 'mixed'
            # Only source declaration evidence; automatic dispatch remains unresolved.
            candidates = [p for p in info.get('providers', []) if p['implementation'] == requested
                and (p['device_declaration'] in ['kDev', 'kDevice']
                     or device.lower() in p['device_declaration'].lower())]
            row['provider_candidates_from_source'] = candidates
            row['backend_from_source'] = (candidates[0]['backend'] if candidates and
                len({p['backend'] for p in candidates}) == 1 else 'unknown')
            row['dispatch_resolution'] = 'automatic_unresolved' if requested == AUTO else 'explicit_index'
            calls.append(row)
    if current: errors.append('unclosed stage')
    save(dest/'stages.json', stages)
    for phase in ['all', 'prefill', 'decode', 'weight_load']:
        with (dest/(phase+'_ops.jsonl')).open('w') as output:
            for row in calls:
                if phase == 'all' or row['phase'] == phase:
                    output.write(json.dumps(row, ensure_ascii=False)+'\n')
    counts = Counter((r['phase'],r['operator_name'],r['requested_implementation'],r['backend_from_source']) for r in calls)
    with (dest/'operator_summary.csv').open('w', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['phase','operator','requested_implementation','backend_from_source','calls'])
        for (phase,op,impl,backend), count in sorted(counts.items()):
            writer.writerow([phase,op,'AUTO' if impl == AUTO else impl,backend,count])
    observed = {r['api_name'] for r in calls}
    public_only = {r['name'] for r in catalog['operators'] if r['public_api_only']}
    summary = {'calls_by_phase': dict(Counter(r['phase'] for r in calls)),
        'unique_operators_by_phase': {p: sorted({r['operator_name'] for r in calls if r['phase']==p})
            for p in ['weight_load','prefill','decode']},
        'observed_public_api_only': sorted(public_only & observed),
        'public_api_only_not_observed': sorted(public_only - observed),
        'unmapped_operators': sorted({r['operator_name'] for r in calls if r['api_name'] is None}),
        'automatic_unresolved_calls': sum(r['requested_implementation'] == AUTO for r in calls),
        'parse_errors': errors,
        'limits': ['Host InfiniOps dispatch calls, not GPU kernel timings or all runtime memory operations.',
            'Tensor metadata is captured by the existing logger; optional tensor arguments may be omitted.',
            'Explicit indices are matched to included source declarations. AUTO does not expose the resolved provider.',
            'Graph disabled and static KV cache; actual TP is in config.json. Call counts aggregate all ranks; existing logger does not expose GPU index or thread ID.',
            'Not observed does not mean never required; this log does not enumerate CanMake probes.']}
    save(dest/'audit_summary.json', summary)
    return calls, stages, summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT/'models/Qwen3-14B-FP32')
    parser.add_argument('--tp',type=int,choices=[1,2],default=2)
    parser.add_argument('--backend',choices=['hygon','nvidia'],default='hygon')
    parser.add_argument('--reference-run',type=Path,help='Reuse verified FP32 reference tokens for exactly matching inputs/checkpoint')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--input-tokens', type=int, default=512)
    parser.add_argument('--output-tokens', type=int, default=32)
    parser.add_argument('--warmups',type=int,default=2)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--run-dir', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.batch_size < 1 or args.input_tokens < 2 or args.output_tokens < 2 or args.warmups < 0:
        parser.error('batch-size >=1, input/output-tokens >=2 required')
    config = json.loads((args.model/'config.json').read_text())
    if args.input_tokens + args.output_tokens > config['max_position_embeddings']:
        parser.error('requested context exceeds model limit')
    if args.worker:
        worker(args)
        return
    from build_operator_catalog import build
    result_root = ROOT/'results/operator-traces'
    dest = result_root/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    dest.mkdir(parents=True)
    (result_root/'latest-run.txt').write_text(str(dest)+'\n')
    (dest/'status').write_text('RUNNING\n')
    save(dest/'config.json', {'model': str(args.model), 'dtype': config.get('torch_dtype',config.get('dtype')),
        'batch_size': args.batch_size, 'input_tokens': args.input_tokens, 'output_tokens': args.output_tokens,
        'graph': False, 'tp': args.tp, 'backend':args.backend,'device_ids':list(range(args.tp)), 'cache': 'static', 'trace_layer': 'InfiniOps Call dispatch',
        'warmups':args.warmups,'warmup_logs_discarded':True,'benchmark_timing_valid': False})
    for path in [Path(__file__), Path(__file__).with_name('build_operator_catalog.py'),
        ROOT/'ops-bw.json',ROOT/'source-versions.json', args.model/'model-manifest.json']:
        if path.exists(): shutil.copy2(path,dest/path.name)
    print('RUN_DIRECTORY', dest, flush=True)
    try:
        catalog = build(dest)
        temporary = Path(os.environ.get('INFINILM_SCRATCH_ROOT','/workspace'))/'infinilm-traces'/dest.name
        temporary.mkdir(parents=True, exist_ok=False)
        raw = temporary/'stderr.log'
        env = dict(os.environ, INFINI_OPS_TRACE_CALLS_DETAILED='1', INFINI_OPS_TRACE_CALLS='0')
        cmd = [sys.executable,str(Path(__file__).resolve()),'--worker','--run-dir',str(dest),
            '--model',str(args.model),'--batch-size',str(args.batch_size),
            '--tp',str(args.tp),'--backend',args.backend,'--input-tokens',str(args.input_tokens),'--output-tokens',str(args.output_tokens),'--warmups',str(args.warmups)]
        if args.reference_run:cmd+=['--reference-run',str(args.reference_run)]
        with (dest/'worker_stdout.log').open('w') as stdout, raw.open('w') as stderr:
            result = subprocess.run(cmd,env=env,stdout=stdout,stderr=stderr)
        shutil.copy2(raw,dest/'raw_stderr.log')
        raw.unlink()
        temporary.rmdir()
        calls, stages, summary = summarize(dest, catalog)
        assert result.returncode == 0, f'Worker failed: inspect {dest}/raw_stderr.log'
        trace_config=json.loads((dest/'config.json').read_text())
        trace_config['engine']=json.loads((dest/'engine-provenance.json').read_text())
        save(dest/'config.json',trace_config)
        assert not summary['parse_errors'], summary['parse_errors']
        begins = [s for s in stages if s['event']=='begin' and s['phase'] in ['prefill','decode']]
        assert len(begins) == args.output_tokens
        for step, event in enumerate(begins):
            length = args.input_tokens if step == 0 else 1
            past = 0 if step == 0 else args.input_tokens+step-1
            assert event['input_shape'] == [args.batch_size,length], event
            assert event['past_kv_lengths'] == [past]*args.batch_size, event
            assert event['total_kv_lengths'] == [past+length]*args.batch_size, event
            assert any(r['step']==step and r['phase']==event['phase'] for r in calls), event
        assert not summary['unmapped_operators'], summary['unmapped_operators']
        assert json.loads((dest/'correctness.json').read_text())['greedy_exact_match']
        (dest/'status').write_text('COMPLETE\n')
        (result_root/'latest-successful-run.txt').write_text(str(dest)+'\n')
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
        print('OPERATOR_TRACE_PASSED',dest,flush=True)
    except BaseException:
        (dest/'status').write_text('FAILED\n')
        raise

if __name__ == '__main__':
    main()
