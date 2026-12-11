"""BW executor: immutable baseline -> model patch -> native build -> gates -> verdict.

Only the controller writes proposal JSON. Model output is never shell code.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import difflib
try:import fcntl
except ImportError:fcntl=None
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from loop_state import decide,experiment_key,patch_key,load_memory,feedback_from,trace_scope

ROOT = Path(os.environ.get('INFINILM_WORK_ROOT','/root/private_data/infinilm-work'))
HOME = ROOT / 'infra-agent'
RUNS = HOME / 'runs'
SOURCE = Path(os.environ.get('INFINILM_SOURCE',str(ROOT/'InfiniLM')))
SCRATCH = Path(os.environ.get('INFINILM_SCRATCH_ROOT','/workspace'))
ACTIVE = HOME / 'active.json'

def save(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def event(run, state, **kwargs):
    data = dict(state=state, time=datetime.now(timezone.utc).isoformat(), **kwargs)
    save(run/'state.json', data)
    with (run/'events.jsonl').open('a') as output:
        output.write(json.dumps(data, ensure_ascii=False)+'\n')
    print(json.dumps(data, ensure_ascii=False), flush=True)

def execute(args, cwd, log, timeout, env=None):
    with log.open('w') as output:
        process = subprocess.Popen(args, cwd=cwd, env=env, stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if code:
        raise RuntimeError(f'Exit {code}: {log}; '+log.read_text(errors='replace')[-5000:])

def validate_task(task):
    if task.get('backend','hygon') not in ['hygon','nvidia']:
        raise ValueError('Unsupported execution backend')
    reference_cap=task.get('reference_max_memory_gib')
    if reference_cap is not None and (type(reference_cap) is not int or not 1 <= reference_cap <= 256):
        raise ValueError('Invalid reference_max_memory_gib')
    for key,maximum in [('max_absolute_error',0.25),('max_relative_l2',0.01)]:
        value=task.get(key,maximum)
        if not isinstance(value,(int,float)) or isinstance(value,bool) or not 0 < value <= maximum:
            raise ValueError('Invalid or loosened correctness threshold: '+key)
    required = ['goal','model','cases','output_tokens','check_tokens','warmups','repeats',
        'max_attempts','minimum_ttft_improvement','maximum_decode_regression',
        'maximum_baseline_drift','allowed_files']
    if any(k not in task for k in required): raise ValueError('Task fields missing')
    if type(task.get('tp',1)) is not int or task.get('tp',1) not in [1,2]:
        raise ValueError('This BW instance supports TP=1 or TP=2 tasks')
    model = Path(task['model']).resolve()
    if not model.is_relative_to(ROOT/'models'): raise ValueError('Model must be under provisioned models')
    config = json.loads((model/'config.json').read_text())
    dtype=config.get('torch_dtype') or config.get('dtype')
    if dtype not in ['float32','float16'] or dtype != task.get('dtype','float32'):
        raise ValueError('Engine precision must match the explicitly declared task dtype')
    if task.get('reference_dtype','float32') not in ['float32','float16']:
        raise ValueError('Unsupported reference precision')
    for key, minimum, maximum in [('output_tokens',2,128),('check_tokens',32,128),
        ('warmups',1,10),('repeats',5,20),('max_attempts',1,5)]:
        if type(task[key]) is not int or not minimum <= task[key] <= maximum:
            raise ValueError(f'Invalid {key}')
    if len(task['cases']) not in range(1,5): raise ValueError('One to four fixed cases required')
    for case in task['cases']:
        batch,length = map(int,case.split(':'))
        if batch < 1 or length < 2 or length+max(task['output_tokens'],task['check_tokens']) > config['max_position_embeddings']:
            raise ValueError('Invalid case')
    for key in ['minimum_ttft_improvement','maximum_decode_regression','maximum_baseline_drift']:
        if not 0 < task[key] < .5: raise ValueError(f'Invalid {key}')
    if not set(task.get('target_cases',task['cases'])) or not set(task.get('target_cases',task['cases'])).issubset(task['cases']):
        raise ValueError('target_cases must be a nonempty subset of cases')
    if not 0 < task.get('maximum_ttft_regression',task['maximum_decode_regression']) < .5:
        raise ValueError('Invalid maximum_ttft_regression')
    for file in task['allowed_files']:
        relative=PurePosixPath(file)
        path=(SOURCE/file).resolve()
        if relative.is_absolute() or '..' in relative.parts or not file.startswith('csrc/') or path.suffix not in ['.cpp','.cc','.hpp','.h']:
            raise ValueError('Edits limited to csrc C++ files')
        if not path.is_relative_to(SOURCE.resolve()) or not path.is_file():
            raise ValueError('Source path not allowed')

def source_manifest(source):
    files=list((source/'csrc').rglob('*'))+list((source/'python').rglob('*.py'))+[source/'xmake.lua']
    files += list((source/'python').rglob('*.so'))
    return {str(p.relative_to(source)): sha(p) for p in files if p.is_file() and '__pycache__' not in p.parts}

def snapshot(source, target):
    target.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source/'csrc', target/'csrc')
    shutil.copytree(source/'python', target/'python', ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(source/'xmake.lua',target/'xmake.lua')
    # Xmake consumes only these headers. Copying dependency tests/docs across
    # the persistent network disk makes each isolated attempt needlessly slow.
    for relative in ['json/single_include','spdlog/include']:
        shutil.copytree(source/'third_party'/relative,target/'third_party'/relative)

def make_context(run, baseline, task, baseline_result, attempt, history, memory):
    context=SCRATCH/'infra-agent-context'/run.name/attempt.name/'context'
    context.mkdir(parents=True)
    shutil.copytree(baseline/'csrc',context/'csrc')
    ops=SOURCE/'third_party/InfiniCore/submodules/InfiniOps'
    sdk=context/'sdk'
    shutil.copytree(ops/'src',sdk/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    save(context/'task.json',task)
    save(context/'baseline_result.json',baseline_result)
    save(context/'experiment_memory.json',memory)
    evidence=context/'evidence';evidence.mkdir()
    logs=context/'history';logs.mkdir()
    for outcome in history:
        number=outcome['attempt'];past=run/f'attempt-{number:03d}'
        save(logs/f'attempt-{number:03d}-feedback.json',feedback_from(outcome))
        for name in ['changes.patch','build.log','failure.json','verdict.json']:
            src=past/name
            if src.exists():
                (logs/f'attempt-{number:03d}-{name}').write_text(src.read_text(errors='replace')[-48000:])
    shutil.copy2(ROOT/'source-versions.json',context/'source-versions.json')
    # Keep the historical context filename for compatibility with stored runs.
    ops_name='ops-nvidia.json' if task.get('backend','hygon')=='nvidia' else 'ops-bw.json'
    shutil.copy2(ROOT/ops_name,context/'ops-bw.json')
    diagnostics=json.loads((ROOT/'current-diagnostics.json').read_text()) if (ROOT/'current-diagnostics.json').exists() else {}
    optimized=diagnostics.get('agent_incumbent_diagnostics',{})
    if optimized.get('extension_sha256')!=baseline_result['provenance']['extension_sha256']:
        optimized=diagnostics.get('optimized_engine',{})
    latest=ROOT/'results/operator-traces/latest-successful-run.txt'
    if optimized.get('extension_sha256')==baseline_result['provenance']['extension_sha256']:
        trace=Path(optimized['operator_trace'])
    else:trace=Path(latest.read_text().strip()) if latest.exists() else None
    if trace:
        for name in ['audit_summary.json','operator_summary.csv','operator_catalog.json','config.json']:
            shutil.copy2(trace/name,context/('trace_'+name))
        trace_config=json.loads((trace/'config.json').read_text())
        scope=trace_scope(trace_config,task,baseline_result['provenance'])
        audit=json.loads((context/'trace_audit_summary.json').read_text())
        audit.update(scope)
        if not scope['usable_for_current_workload']:
            audit={**scope,'historical_trace_config':trace_config}
        save(context/'trace_audit_summary.json',audit)
    profiles=Path(optimized.get('gpu_profiles','/nonexistent'))
    if not (profiles/'workload.json').exists():profiles=profiles/'candidate'
    if (profiles/'workload.json').exists():
        meta=json.loads((profiles/'workload.json').read_text())
        if meta.get('model')==task['model'] and meta.get('tp')==task.get('tp',1) and meta.get('extension_sha256')==baseline_result['provenance']['extension_sha256']:
            for name in ['summary.json','gpu-phases.csv','gpu-kernels.csv','host-apis.csv','workload.json']:
                if (profiles/name).exists():shutil.copy2(profiles/name,evidence/name)
    inventory=[{'path':str(p.relative_to(context)),'bytes':p.stat().st_size} for root in ['csrc','sdk','evidence','history']
        for p in (context/root).rglob('*') if p.is_file()]
    save(context/'evidence-index.json',inventory)
    with tarfile.open(attempt/'context.tar.gz','w:gz') as archive:
        archive.add(context,arcname='context')

def patch_candidate(source, candidate, proposal, allowed, attempt):
    edits=proposal.get('edits',[])
    if not 1 <= len(edits) <= 8: raise ValueError('Need 1..8 exact replacement edits')
    snapshot(source,candidate)
    before={}
    before_hashes={}
    for edit in edits:
        name=edit['path']
        if name not in allowed: raise ValueError('Edit outside task allowlist: '+name)
        path=candidate/name
        if not path.resolve().is_relative_to(candidate.resolve()) or path.is_symlink(): raise ValueError('Unsafe edit path')
        text=path.read_text()
        before.setdefault(name,text)
        before_hashes.setdefault(name,sha(path))
        if not edit['old'] or edit['old']==edit['new'] or text.count(edit['old']) != 1:
            raise ValueError('old text must match exactly once: '+name)
        path.write_text(text.replace(edit['old'],edit['new'],1))
    diff=''.join(''.join(difflib.unified_diff(old.splitlines(True),(candidate/name).read_text().splitlines(True),
        fromfile='a/'+name,tofile='b/'+name)) for name,old in before.items())
    changed=sum(line.startswith(('+','-')) and not line.startswith(('+++','---')) for line in diff.splitlines())
    if not 1 <= changed <= 500: raise ValueError('Patch too large or empty')
    (attempt/'changes.patch').write_text(diff)
    save(attempt/'patch_manifest.json',{name:{'before_sha256':before_hashes[name],
        'after_sha256':sha(candidate/name)} for name,old in before.items()})

def build_candidate(candidate, attempt, run):
    env=os.environ.copy()
    build=SCRATCH/'infra-agent-build'/run.name/attempt.name
    build.mkdir(parents=True)
    execute(['xmake','f','-y','-m','release','--cxx11-abi=1','--builddir='+str(build)],candidate,attempt/'configure.log',180,env)
    execute(['xmake','build','-j6','_infinilm'],candidate,attempt/'build.log',1800,env)
    execute(['xmake','install','infinilm_runtime'],candidate,attempt/'install-runtime.log',120,env)
    execute(['xmake','install','_infinilm'],candidate,attempt/'install-extension.log',120,env)
    libraries=list((candidate/'python').glob('_infinilm*.so'))
    if len(libraries)!=1: raise RuntimeError('Expected one built extension')
    save(attempt/'build_result.json',{'passed':True,'build_dir':str(build),
        'extension':str(libraries[0]),'extension_sha256':sha(libraries[0]),
        'runtime_sha256':sha(candidate/'python/infinilm/_lib/libinfinilm_runtime.so')})

def measure(source, directory, task):
    directory.mkdir()
    env=os.environ.copy()
    env['PYTHONPATH']=str(source/'python')
    env['LD_LIBRARY_PATH']=str(source/'python/infinilm/_lib')+':'+env.get('LD_LIBRARY_PATH','')
    env['INFINI_OPS_TRACE_CALLS_DETAILED']='0'
    env['INFINI_OPS_TRACE_CALLS']='0'
    args=[str(Path(os.environ['VIRTUAL_ENV'])/'bin/python'),str(HOME/'agent_measure.py'),
        str(source),str(directory/'provenance.json'),'--model',task['model'],
        '--results-root',str(directory/'measurements'),'--cases',*task['cases'],
        '--reference-dtype',task.get('reference_dtype','float32'),'--output-tokens',str(task['output_tokens']),
        '--tp',str(task.get('tp',1)),
        '--backend',task.get('backend','hygon'),
        '--check-tokens',str(task['check_tokens']),'--warmups',str(task['warmups']),
        '--repeats',str(task['repeats'])]
    if task.get('reference_max_memory_gib'):
        args+=['--reference-max-memory-gib',str(task['reference_max_memory_gib'])]
    if task.get('reference_device_map'):
        args+=['--reference-device-map',task['reference_device_map']]
    args+=['--max-absolute-error',str(task.get('max_absolute_error',0.25)),
           '--max-relative-l2',str(task.get('max_relative_l2',0.01))]
    execute(args,ROOT,directory/'run.log',1200,env)
    latest=directory/'measurements/latest-successful-run.txt'
    result=Path(latest.read_text().strip())
    correctness=json.loads((result/'correctness.json').read_text())
    if not correctness['passed']: raise RuntimeError('Correctness gate failed')
    data=json.loads((result/'summary.json').read_text())
    return {'directory':str(result),'cases':data['cases'],'correctness':correctness,
        'provenance':json.loads((directory/'provenance.json').read_text())}

def run_job(run,resume=False):
    from execution_loop import run_job as execute_loop
    return execute_loop(sys.modules[__name__],run,resume)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if fcntl is None:raise RuntimeError('Native worker requires Linux')
    def stop_worker(signum,frame):raise InterruptedError('Worker was stopped')
    signal.signal(signal.SIGTERM,stop_worker)
    path=args.run.resolve()
    if not path.is_relative_to(RUNS.resolve()):raise ValueError('Run outside executor root')
    run_job(path,args.resume)
