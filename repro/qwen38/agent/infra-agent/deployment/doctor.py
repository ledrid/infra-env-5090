"""Read-only target checks; does not load model weights or start an experiment."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

AGENT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(AGENT))
from runtime_config import load_profile,apply_profile

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--on-target',action='store_true')
    args=p.parse_args();cfg=apply_profile(argparse.Namespace(),load_profile(args.config))
    result={'configuration_valid':True,'target_checks_performed':args.on_target,'checks':{},
            'native_end_to_end_verified':False,'official_edge_target_confirmed':False,'endpoint_connectivity_checked':False}
    if args.on_target:
        root=Path(cfg.workspace_root);repo=Path(cfg.workspace_environment['INFINILM_SOURCE'])
        paths={'activate':root/'activate.sh','repository':repo/'xmake.lua','ops':root/'ops-bw.json',
            'benchmark':root/'benchmark_qwen_sweep.py','model_config':Path(cfg.model)/'config.json' if cfg.model else root/'MISSING_MODEL'}
        paths['model_manifest']=Path(cfg.model)/'model-manifest.json' if cfg.model else root/'MISSING_MANIFEST'
        paths['sdk_headers']=Path(os.environ.get('INFINI_ROOT',str(root/'prefix')))/'include/infini/ops.h'
        result['checks'].update({key:path.is_file() for key,path in paths.items()})
        for program in ['xmake','gcc','g++','cmake','ninja','hipcc']:result['checks']['tool_'+program]=shutil.which(program) is not None
        for module in ['torch','transformers','numpy']:
            result['checks']['python_'+module]=importlib.util.find_spec(module) is not None
        if cfg.planner_provider=='codex_cli':result['checks']['code_model_cli']=shutil.which('codex') is not None
        else:
            result['checks']['code_model_endpoint_configured']=bool(cfg.planner_config.get('base_url') and cfg.planner_config.get('model'))
            result['checks']['code_model_credential_present']=bool(os.environ.get(cfg.planner_config.get('api_key_env','AGENT_API_KEY')))
        if paths['model_config'].exists():
            model=json.loads(paths['model_config'].read_text());result['checks']['runtime_precision_float32']=(model.get('torch_dtype') or model.get('dtype'))=='float32'
    result['passed']=all(result['checks'].values())
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['passed'] else 2

if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,FileNotFoundError) as error:
        print(json.dumps({'passed':False,'configuration_error':str(error)},ensure_ascii=False));sys.exit(2)
