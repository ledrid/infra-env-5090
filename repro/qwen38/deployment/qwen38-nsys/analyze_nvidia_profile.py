"""Analyze synchronized FWD NVTX windows, keeping per-GPU and host sums separate."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

def union_ns(intervals):
    total=0;right=None
    for start,end in sorted(intervals):
        if right is None or start>right:total+=end-start;right=end
        elif end>right:total+=end-right;right=end
    return total

def analyze(database,destination,workload=None):
    destination.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(database);c.row_factory=sqlite3.Row
    tables={r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    strings=dict(c.execute('select id,value from StringIds'))
    assert 'NVTX_EVENTS' in tables,'No NVTX phase ranges captured'
    windows=[]
    for r in c.execute('select * from NVTX_EVENTS where end is not null order by start'):
        name=r['text'] or strings.get(r['textId'],'')
        if name.startswith('FWD|'):
            fields=dict(part.split('=',1) for part in name.split('|')[1:])
            windows.append({'start':r['start'],'end':r['end'],**fields})
    assert windows,'No FWD windows captured'
    phases={};gpu=defaultdict(lambda:{'compute_ns':0,'communication_ns':0,'copy_ns':0,'memset_ns':0,'intervals':[],'events':0,'copy_bytes':0})
    kernels=defaultdict(lambda:[0,0]);apis=defaultdict(lambda:[0,0])
    for w in windows:
        key=(int(w['b']),int(w['i']),w['phase'])
        item=phases.setdefault(key,{'forward_calls':0,'wall_ns':0})
        item['forward_calls']+=1;item['wall_ns']+=w['end']-w['start']
    def scope(start,end):
        for w in windows:
            if w['start']<=start and end<=w['end']:
                return (int(w['b']),int(w['i']),w['phase'])
        return None
    for table,kind in [('CUPTI_ACTIVITY_KIND_KERNEL','kernel'),('CUPTI_ACTIVITY_KIND_MEMCPY','copy'),('CUPTI_ACTIVITY_KIND_MEMSET','memset')]:
        if table not in tables:continue
        for r in c.execute('select * from '+table):
            key=scope(r['start'],r['end'])
            if key is None:continue
            device=r['deviceId'];duration=r['end']-r['start'];item=gpu[key+(device,)]
            item['events']+=1;item['intervals'].append((r['start'],r['end']))
            if kind=='kernel':
                name=strings.get(r['demangledName'],'unknown')
                category='communication' if 'nccl' in name.lower() else 'compute'
                item[category+'_ns']+=duration
                bucket=kernels[key+(device,category,name)];bucket[0]+=1;bucket[1]+=duration
            else:
                item[kind+'_ns']+=duration
                if kind=='copy':item['copy_bytes']+=r['bytes']
    for table in ['CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER']:
        if table not in tables:continue
        for r in c.execute('select * from '+table):
            key=scope(r['start'],r['end'])
            if key is None:continue
            name=strings.get(r['nameId'],'unknown')
            category='synchronization' if 'Synchronize' in name else ('copy' if 'Memcpy' in name else 'other')
            bucket=apis[key+(table,category,name)];bucket[0]+=1;bucket[1]+=r['end']-r['start']
    rows=[]
    for key,item in sorted(gpu.items()):
        phase=phases[key[:3]];active=union_ns(item['intervals'])
        rows.append({'batch':key[0],'input_tokens':key[1],'phase':key[2],'device':key[3],
            'forward_calls':phase['forward_calls'],'wall_ms':phase['wall_ns']/1e6,'gpu_active_union_ms':active/1e6,
            'gpu_inactive_window_ms':max(0,phase['wall_ns']-active)/1e6,
            **{k.removesuffix('_ns')+'_ms':item[k]/1e6 for k in ['compute_ns','communication_ns','copy_ns','memset_ns']},
            'gpu_events':item['events'],'copy_bytes':item['copy_bytes']})
    kernel_rows=[dict(batch=k[0],input_tokens=k[1],phase=k[2],device=k[3],category=k[4],name=k[5],calls=v[0],total_ms=v[1]/1e6)
                 for k,v in sorted(kernels.items(),key=lambda kv:-kv[1][1])]
    api_rows=[dict(batch=k[0],input_tokens=k[1],phase=k[2],api_layer=k[3],category=k[4],name=k[5],calls=v[0],total_ms=v[1]/1e6)
              for k,v in sorted(apis.items(),key=lambda kv:-kv[1][1])]
    for filename,data in [('gpu-phases.csv',rows),('gpu-kernels.csv',kernel_rows),('host-apis.csv',api_rows)]:
        assert data,filename+' is empty'
        with (destination/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    metadata=json.loads(workload.read_text()) if workload else {}
    if metadata:
        assert metadata['passed'] and metadata['profile']
        for case in metadata['cases']:
            b,n=case['batch'],case['input_tokens']
            for phase,expected in [('prefill',1),('decode',len(case['runs'][0]['output_token_ids'][0])-1)]:
                assert phases[(b,n,phase)]['forward_calls']==expected
                assert {r['device'] for r in rows if (r['batch'],r['input_tokens'],r['phase'])==(b,n,phase)}==set(range(metadata['tp']))
        (destination/'workload.json').write_text(json.dumps(metadata,indent=2)+'\n')
    c.close()
    report={'database':str(database),'database_sha256':hashlib.sha256(database.read_bytes()).hexdigest(),
        'phase_windows':len(windows),'gpu_phases':rows,'top_kernels':kernel_rows[:40],'top_host_apis':api_rows[:40],
        'timing_valid_for_performance_gate':False,
        'interpretation':'Each FWD waits for all TP GPUs. GPU activity is assigned by fully enclosed timestamps across worker threads. Kernel durations and host API sums can overlap; do not add across GPUs or add API sums to wall time. Inactive GPU windows include host work and dependency waits, not only synchronization.',
        'source':'https://docs.nvidia.com/nsight-systems/AnalysisGuide/'}
    (destination/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'phase_windows':len(windows),'gpu_rows':len(rows),'output':str(destination)}))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('database',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--workload',type=Path)
    args=p.parse_args();analyze(args.database,args.output,args.workload)
