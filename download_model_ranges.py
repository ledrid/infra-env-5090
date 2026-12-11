"""Parallel verified byte ranges; reuse contiguous legacy .partial prefixes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import socket
from pathlib import Path
import threading
import time
import urllib.request
import download_pinned_model as pinned

CHUNK = 128 * 1024 * 1024
dns_lock = threading.Lock()
dns_cache = {}
dns_overrides = json.loads(Path(os.environ['INFINILM_DNS_OVERRIDES']).read_text()) if os.environ.get('INFINILM_DNS_OVERRIDES') else {}
dns_round = {}
original_getaddrinfo = socket.getaddrinfo
def cached_getaddrinfo(*args, **kwargs):
    key = (args, tuple(sorted(kwargs.items())))
    with dns_lock:
        if args[0] in dns_overrides:
            addresses=dns_overrides[args[0]]
            index=dns_round.get(args[0],0)%len(addresses)
            dns_round[args[0]]=index+1
            return original_getaddrinfo(addresses[index],*args[1:],**kwargs)
        if key not in dns_cache:
            result = original_getaddrinfo(*args, **kwargs)
            ipv4 = [item for item in result if item[0] == socket.AF_INET]
            dns_cache[key] = ipv4 or result
        return dns_cache[key]
socket.getaddrinfo = cached_getaddrinfo
lock = threading.Lock()
root = pinned.MODEL
entries = json.loads((root/'hub-metadata.json').read_text())['siblings']
jobs = []
states = {}
for entry in entries:
    name = entry['rfilename']
    if not name.endswith('.safetensors') or pinned.verify(root/name, entry):
        continue
    partial = root/(name+'.partial')
    statefile = root/(name+'.ranges.json')
    if statefile.exists():
        state = json.loads(statefile.read_text())
        assert state['size'] == entry['size'] and state['revision'] == pinned.REVISION
    else:
        start = partial.stat().st_size if partial.exists() else 0
        assert start <= entry['size']
        state = {'revision':pinned.REVISION,'size':entry['size'],'prefix':start,'complete':[]}
        statefile.write_text(json.dumps(state))
    fd = os.open(partial, os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, entry['size'])
    states[name] = (entry, partial, statefile, state, fd)
    for start in range(state['prefix'], entry['size'], CHUNK):
        end = min(start+CHUNK, entry['size'])
        if start not in state['complete']:
            jobs.append((name, start, end))

def fetch(job):
    name, start, end = job
    entry, partial, statefile, state, fd = states[name]
    for attempt in range(12):
        try:
            request = urllib.request.Request(
                'https://modelscope.cn/models/Qwen/Qwen3-14B/resolve/master/'+name,
                headers={'Range':f'bytes={start}-{end-1}','User-Agent':'InfiniLM-verified-deployment/1.0'})
            with urllib.request.urlopen(request,timeout=90) as response:
                assert response.status == 206
                assert response.headers.get('Content-Range','').startswith(f'bytes {start}-{end-1}/')
                offset = start
                while offset < end:
                    block = response.read(min(4*1024*1024, end-offset))
                    if not block: raise IOError('Incomplete range')
                    written = os.pwrite(fd, block, offset)
                    assert written == len(block)
                    offset += written
                assert not response.read(1), 'Oversized range'
            os.fsync(fd)
            with lock:
                state['complete'].append(start)
                temporary = statefile.with_suffix('.tmp')
                temporary.write_text(json.dumps(state))
                temporary.replace(statefile)
            print('RANGE_COMPLETE',name,start,end,flush=True)
            return
        except Exception as error:
            print('RETRY',name,start,attempt+1,type(error).__name__,str(error)[:160],flush=True)
            if attempt == 11: raise
            time.sleep(attempt+1)

try:
    with ThreadPoolExecutor(max_workers=int(os.environ.get('INFINILM_DOWNLOAD_WORKERS','8'))) as pool:
        for future in as_completed([pool.submit(fetch,job) for job in jobs]):future.result()
finally:
    for entry, partial, statefile, state, fd in states.values():os.close(fd)
for name,(entry,partial,statefile,state,fd) in states.items():
    assert pinned.verify(partial,entry), 'Official pinned hash mismatch: '+name
    partial.replace(root/name)
    print('OFFICIAL_HASH_VERIFIED',name,flush=True)
pinned.main()
