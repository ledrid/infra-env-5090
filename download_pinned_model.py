"""Fetch ModelScope weight bytes, verify pinned official HF hashes, create FP32 view."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import urllib.request

ROOT=Path(os.environ.get('INFINILM_WORK_ROOT','/root/private_data/infinilm-work'))
MODEL=ROOT/'models/Qwen3-14B'
RUNTIME=ROOT/'models/Qwen3-14B-FP32'
REVISION='40c069824f4251a91eefaf281ebe4c544efd3e18'
LOCK=threading.Lock()

def digest(path,algorithm='sha256'):
    h=hashlib.new(algorithm)
    if algorithm=='sha1': h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def verify(path,entry):
    if not path.exists() or path.stat().st_size!=entry['size']: return False
    official=entry.get('lfs',{}).get('sha256')
    return digest(path)==official if official else digest(path,'sha1')==entry['blobId']

def main():
    meta=json.loads((MODEL/'hub-metadata.json').read_text())
    assert meta['id']=='Qwen/Qwen3-14B' and meta['sha']==REVISION
    entries=[e for e in meta['siblings'] if not e['rfilename'].startswith('.')]
    for e in entries:
        p=Path(e['rfilename'])
        assert len(p.parts)==1 and not p.is_absolute()
    verified={}
    def get(entry):
        name=entry['rfilename']
        path=MODEL/name
        if verify(path,entry):
            print('ALREADY_VERIFIED',name,flush=True)
        else:
            temporary=path.with_name(name+'.partial')
            for attempt in range(6):
                try:
                    start=temporary.stat().st_size if temporary.exists() else 0
                    if start>entry['size']: raise RuntimeError('Partial file larger than official file')
                    if start<entry['size']:
                        url='https://modelscope.cn/models/Qwen/Qwen3-14B/resolve/master/'+name
                        headers={'User-Agent':'InfiniLM-BW-model-deployment/1.0'}
                        if start:headers['Range']=f'bytes={start}-'
                        request=urllib.request.Request(url,headers=headers)
                        with urllib.request.urlopen(request,timeout=90) as response:
                            if start:
                                assert response.status==206 and response.headers.get('Content-Range','').startswith(f'bytes {start}-'), 'Server did not honor resume range'
                            last=start
                            with temporary.open('ab' if start else 'wb') as output:
                                while True:
                                    block=response.read(4*1024*1024)
                                    if not block:break
                                    output.write(block)
                                    start+=len(block)
                                    if start>entry['size']:raise RuntimeError('Response larger than official file')
                                    if start-last>=256*1024*1024:
                                        print('DOWNLOAD_PROGRESS',name,start,entry['size'],flush=True)
                                        last=start
                    assert verify(temporary,entry),'Pinned official hash/size verification failed: '+name
                    temporary.replace(path)
                    break
                except Exception as error:
                    print('DOWNLOAD_RETRY',name,attempt+1,type(error).__name__,str(error)[:220],flush=True)
                    if attempt==5:raise
                    time.sleep(2+attempt)
            print('OFFICIAL_HASH_VERIFIED',name,flush=True)
        record={'bytes':path.stat().st_size,'sha256':entry.get('lfs',{}).get('sha256') or digest(path),
            'official_lfs_sha256':entry.get('lfs',{}).get('sha256'),'official_git_blob_sha1':entry.get('blobId')}
        with LOCK:
            verified[name]=record
            temporary=MODEL/'verification-progress.json.tmp'
            temporary.write_text(json.dumps({'verified':verified,'total_files':len(entries)},indent=2)+'\n')
            temporary.replace(MODEL/'verification-progress.json')
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(get,entries))
    config=json.loads((MODEL/'config.json').read_text())
    assert config['model_type']=='qwen3' and config['num_hidden_layers']==40
    RUNTIME.mkdir(exist_ok=True)
    for e in entries:
        name=e['rfilename']
        if name=='config.json':continue
        dest=RUNTIME/name
        if not dest.exists():dest.symlink_to(MODEL/name)
    original=config.get('torch_dtype',config.get('dtype'))
    config['torch_dtype']='float32'
    if 'dtype' in config:config['dtype']='float32'
    (RUNTIME/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    manifest={'model_id':'Qwen/Qwen3-14B','revision':REVISION,'source':'https://huggingface.co/Qwen/Qwen3-14B',
        'weight_download_source':'ModelScope mirror; bytes verified against the pinned official HF LFS SHA256',
        'original_checkpoint_dtype':original,'runtime_dtype':'float32','original_path':str(MODEL),
        'runtime_path':str(RUNTIME),'dtype_override':'Separate FP32 config; original BF16 weights are cast by the existing loader',
        'files':verified,'runtime_config_sha256':digest(RUNTIME/'config.json')}
    (MODEL/'model-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (RUNTIME/'model-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (MODEL/'download-status').write_text('COMPLETE\n')
    print('QWEN3_14B_FP32_READY',RUNTIME,flush=True)

if __name__=='__main__':main()
