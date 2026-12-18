"""Stage a new workspace from a verified bundle. Never overwrites an existing workspace."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from bundle_integrity import verify

def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--engine-state',choices=['original','baseline','candidate'],default='baseline');p.add_argument('--check',action='store_true')
    args=p.parse_args();bundle=args.bundle.resolve();target=args.workspace.resolve()
    count=verify(bundle)
    if target.exists():raise ValueError('Workspace already exists; choose a new empty path')
    if target.is_relative_to(bundle):raise ValueError('Workspace must be outside the submission bundle')
    print(json.dumps({'verified_bundle_files':count,'workspace':str(target),'engine_state':args.engine_state,
        'writes_performed':not args.check,'model_weights_included':False},ensure_ascii=False))
    if args.check:return
    target.mkdir(parents=True)
    with tarfile.open(bundle/'engine/infinilm-pinned-sources.tar.gz') as tar:tar.extractall(target,filter='data')
    repo=target/'InfiniLM'
    for patch in ([] if args.engine_state=='original' else ['base.patch'])+(['agent.patch'] if args.engine_state=='candidate' else []):
        path=bundle/'engine'/patch
        subprocess.run(['git','apply','--check',str(path)],cwd=repo,check=True)
        subprocess.run(['git','apply',str(path)],cwd=repo,check=True)
    shutil.copytree(bundle/'agent',target/'infra-agent',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(bundle/'dependencies/wheels',target/'wheels')
    for name in ['xmake-v3.1.3.gz.run']:shutil.copy2(bundle/'dependencies'/name,target/name)
    for path in (bundle/'engine/workspace-files').iterdir():
        dest=target/path.name
        if path.is_dir():shutil.copytree(path,dest)
        else:shutil.copy2(path,dest)
    (target/'.sources-extracted').write_text('Verified pinned source archive staged by submission installer.\n')
    (target/'reproduction.json').write_text(json.dumps({'engine_state':args.engine_state,'bundle_files_verified':count,
        'native_build_completed':False,'model_weights_provisioned':False},indent=2)+'\n')
    print('WORKSPACE_STAGED; provision the documented base image/venv and model weights before building.')

if __name__=='__main__':main()
