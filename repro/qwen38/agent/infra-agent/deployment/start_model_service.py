"""Start an explicitly configured model service, or the pinned InfiniLM server."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

AGENT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(AGENT))
from runtime_config import load_profile,apply_profile

def main():
    p=argparse.ArgumentParser();p.add_argument('--command-config',type=Path)
    p.add_argument('--inference-profile',type=Path);p.add_argument('--source',type=Path)
    p.add_argument('--tp',type=int,choices=[1,2],default=2);p.add_argument('--port',type=int,default=8000)
    p.add_argument('--check',action='store_true');args=p.parse_args()
    if bool(args.command_config)==bool(args.inference_profile):p.error('Choose exactly one service configuration')
    env=os.environ.copy()
    if args.command_config:
        cfg=json.loads(args.command_config.read_text(encoding='utf-8'))
        if set(cfg)!={'command'} or not isinstance(cfg['command'],list) or not cfg['command'] or not all(isinstance(x,str) for x in cfg['command']):raise ValueError('Service command must be a nonempty argv list')
        def expand(value):
            def sub(m):
                if m[1] not in env:raise ValueError('Missing environment variable: '+m[1])
                return env[m[1]]
            return re.sub(r'\$\{([A-Z_][A-Z0-9_]*)\}',sub,value)
        command=[expand(x) for x in cfg['command']]
    else:
        cfg=apply_profile(argparse.Namespace(),load_profile(args.inference_profile))
        if not cfg.model:raise ValueError('Configure a provisioned model directory')
        if not args.source:raise ValueError('Pass an explicitly validated --source checkout')
        script=args.source/'python/infinilm/server/inference_server.py'
        if not script.is_file():raise ValueError('InfiniLM server source is unavailable')
        if not 0<args.port<65536:raise ValueError('Invalid service port')
        env.update(cfg.workspace_environment)
        env['PYTHONPATH']=str(args.source/'python');env['LD_LIBRARY_PATH']=str(args.source/'python/infinilm/_lib')+':'+env.get('LD_LIBRARY_PATH','')
        command=[sys.executable,str(script),'--model',cfg.model,'--device','hygon','--tp',str(args.tp),
            '--host','127.0.0.1','--port',str(args.port),'--max-new-tokens','32','--max-batch-size','1']
    # Do not print service arguments: a user-supplied command may include credentials.
    if args.check:print('SERVICE_CONFIGURATION_VALID; service was not started');return
    if args.inference_profile:
        import fcntl
        lock=Path(cfg.workspace_root)/'results/qwen-practice/pipeline.lock';lock.parent.mkdir(parents=True,exist_ok=True)
        handle=os.open(lock,os.O_CREAT|os.O_WRONLY,0o600)
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:os.close(handle);raise RuntimeError('Another GPU workload holds the inference lock')
        os.set_inheritable(handle,True)
    print('STARTING_CONFIGURED_MODEL_SERVICE',flush=True)
    os.execvpe(command[0],command,env)

if __name__=='__main__':main()
