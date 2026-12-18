"""Verify a supplied checkpoint against its manifest and create an FP32 runtime view."""
import argparse
import json
from pathlib import Path,PurePosixPath
from bundle_integrity import sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--check',action='store_true');args=p.parse_args()
    source=args.source.resolve();out=args.output.resolve();manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    if out.exists():raise ValueError('Runtime view already exists')
    if not manifest.get('model_id') or not manifest.get('revision') or not manifest.get('files'):raise ValueError('Provide pinned model identity and file hashes')
    files={}
    for name,info in manifest['files'].items():
        rel=PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or '\\' in name:raise ValueError('Unsafe model filename')
        path=source.joinpath(*rel.parts)
        if not path.resolve().is_relative_to(source):raise ValueError('Model file escapes source directory')
        if path.stat().st_size!=info['bytes'] or sha(path)!=info['sha256']:raise ValueError('Model checksum mismatch: '+name)
        files[name]=info
    if 'config.json' not in files:raise ValueError('Manifest must pin config.json')
    if not any(name.endswith('.safetensors') for name in files):raise ValueError('Current model adapter requires pinned safetensors weights')
    print('MODEL_FILES_VERIFIED',len(files),flush=True)
    if args.check:return
    out.mkdir(parents=True)
    for name in files:
        if name in ['config.json','model-manifest.json']:continue
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(source/name)
    config=json.loads((source/'config.json').read_text(encoding='utf-8'));config['torch_dtype']='float32'
    if 'dtype' in config:config['dtype']='float32'
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    result={'model_id':manifest['model_id'],'revision':manifest['revision'],'files':files,
        'runtime_dtype':'float32','runtime_config_sha256':sha(out/'config.json'),
        'original_path':str(source),'runtime_path':str(out),'purpose':'Explicitly provisioned model; official contest designation is external'}
    (out/'model-manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('FP32_RUNTIME_VIEW_CREATED',out)

if __name__=='__main__':main()
