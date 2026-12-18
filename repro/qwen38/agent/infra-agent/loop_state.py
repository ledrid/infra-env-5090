"""Portable feedback, provenance and experiment-memory rules; no GPU or SSH access."""
import hashlib
import json
import re
from pathlib import Path, PurePosixPath


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def experiment_key(task,manifest,hardware=None):
    keys=['model','dtype','reference_dtype','tp','backend','reference_max_memory_gib','reference_device_map','cases','target_cases','output_tokens','check_tokens','warmups','repeats',
        'minimum_ttft_improvement','maximum_ttft_regression','maximum_decode_regression','maximum_baseline_drift',
        'max_absolute_error','max_relative_l2']
    return digest({'workload':{k:task.get(k) for k in keys},'baseline':manifest,'hardware':hardware})


def patch_key(proposal):
    return digest(proposal.get('edits',[]))


def feedback_from(outcome):
    result={k:outcome[k] for k in ['attempt','status','stage','error','proposal_fingerprint','comparisons','reason','baseline_source','candidate_source'] if k in outcome}
    if outcome.get('status')=='DISCARD':
        result['next_step']='Explain failed gates, then choose a materially different patch. Do not repeat this candidate.'
    elif outcome.get('status')=='KEEP':
        result['next_step']='The accepted candidate is now the incumbent. Use the new context and preserve the verified improvement.'
    elif outcome.get('status')=='RETEST_REQUIRED':
        result['next_step']='Baseline drift prevents a reliable performance conclusion; do not describe this as proof the code is slower.'
    else:
        result['next_step']='Read the recorded error/logs and correct its cause before proposing another candidate.'
    return result


def trace_scope(config,task,provenance):
    shape=f"{config.get('batch_size')}:{config.get('input_tokens')}"
    reasons=[]
    if config.get('model')!=task['model']:reasons.append('different_model')
    if config.get('backend','hygon')!=task.get('backend','hygon'):reasons.append('different_backend')
    if config.get('tp')!=task.get('tp',1):reasons.append('different_tp')
    if shape not in task['cases']:reasons.append('different_input_shape')
    if config.get('output_tokens')!=task['output_tokens']:reasons.append('different_output_length')
    engine=config.get('engine',{})
    if engine.get('extension_sha256')!=provenance.get('extension_sha256'):reasons.append('different_or_unknown_engine')
    return {'usable_for_current_workload':not reasons,'reasons':reasons,'covered_cases':[shape] if not reasons else [],
        'uncovered_cases':[c for c in task['cases'] if c!=shape],
        'warning':'Call counts are only applicable to the covered case, not all task cases.'}


def load_memory(path,key):
    if not path.exists():return []
    records=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        record=json.loads(line)
        if record.get('experiment_key')==key:records.append(record)
    return records


def safe_context_file(context,name,max_bytes=65536):
    if len(name)>1024:raise ValueError('Evidence path exceeds length limit')
    match=re.fullmatch(r'([^#]+)(?:#L(\d+)-L(\d+))?',name)
    if not match:raise ValueError('Invalid evidence path/range')
    name,start,end=match.groups()
    relative=PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in name:
        raise ValueError('Only relative evidence paths are allowed')
    if not relative.parts or relative.parts[0] not in ['csrc','sdk','evidence','history']:
        raise ValueError('Readable roots: csrc/, sdk/, evidence/, history/')
    root=context.resolve();path=(root/Path(*relative.parts)).resolve()
    if not path.is_relative_to(root) or not path.is_file():raise ValueError('Evidence file is unavailable: '+name)
    if path.stat().st_size>2_000_000:raise ValueError('Evidence file exceeds file-size limit')
    content=path.read_text(encoding='utf-8')
    if start:
        start,end=int(start),int(end)
        if start<1 or end<start or end-start>=200:raise ValueError('Read ranges support at most 200 lines')
        content='\n'.join(content.splitlines()[start-1:end])
    if len(content.encode())>max_bytes:raise ValueError('Evidence exceeds read limit; request #Lstart-Lend')
    return content


def decide(task,before,candidate,after):
    comparisons=[]
    targets=set(task.get('target_cases',task['cases']))
    for b,c,a in zip(before['cases'],candidate['cases'],after['cases'],strict=True):
        identity=lambda row:(row['batch_size'],row['input_tokens_per_sequence'])
        if not identity(b)==identity(c)==identity(a):raise ValueError('Different workloads')
        label=':'.join(map(str,identity(b)));target=label in targets
        t='ttft_ms_median';d='mean_decode_itl_ms_median'
        improvement=1-c[t]/min(b[t],a[t]);decode=c[d]/min(b[d],a[d])-1
        td=abs(a[t]/b[t]-1);dd=abs(a[d]/b[d]-1)
        spread=max((x['ttft_ms_max']-x['ttft_ms_min'])/x[t] for x in [a,b])
        threshold=max(task['minimum_ttft_improvement'],spread)
        valid=max(td,dd)<=task['maximum_baseline_drift']
        ttft_pass=improvement>=threshold if target else improvement>=-task.get('maximum_ttft_regression',task['maximum_decode_regression'])
        failed=[]
        if not valid:failed.append('baseline_drift')
        if not ttft_pass:failed.append('target_ttft_gain' if target else 'fallback_ttft_regression')
        if decode>task['maximum_decode_regression']:failed.append('decode_regression')
        comparisons.append({'case':identity(b),'is_target':target,'baseline_before_ttft_ms':b[t],
            'candidate_ttft_ms':c[t],'baseline_after_ttft_ms':a[t],'baseline_before_decode_itl_ms':b[d],
            'candidate_decode_itl_ms':c[d],'baseline_after_decode_itl_ms':a[d],
            'ttft_improvement_fraction':improvement,'required_ttft_improvement_fraction':threshold if target else None,
            'decode_regression_fraction':decode,'baseline_ttft_drift_fraction':td,'baseline_decode_drift_fraction':dd,
            'failed_gates':failed,'passed':not failed})
    if not comparisons:raise ValueError('No measurements')
    accepted=all(r['passed'] for r in comparisons)
    reason='accepted' if accepted else 'baseline_drift' if any('baseline_drift' in r['failed_gates'] for r in comparisons) else 'performance_gates'
    return {'decision':'KEEP' if accepted else 'DISCARD','reason':reason,'correctness_passed':True,
        'comparisons':comparisons,'method':'Bracketing baselines, fixed workload, target improvement plus fallback/decode regression gates.'}
