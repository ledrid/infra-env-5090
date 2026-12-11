"""Explicit Linux workspace configuration shared by controller and worker."""
import json
import os
from pathlib import Path, PurePosixPath
import re
from urllib.parse import urlsplit

DEFAULT_ROOT='/root/private_data/infinilm-work'


def absolute_posix(value,label):
    if not isinstance(value,str) or not PurePosixPath(value).is_absolute() or '..' in PurePosixPath(value).parts:
        raise ValueError(label+' must be an absolute Linux path without ..')
    if any(c in value for c in ['\n','\r','\x00']):raise ValueError('Invalid path')
    return value.rstrip('/') or '/'


def workspace_env(root=DEFAULT_ROOT,repo=None,scratch='/workspace'):
    root=absolute_posix(root,'workspace_root')
    return {'INFINILM_WORK_ROOT':root,'INFINILM_SOURCE':absolute_posix(repo or root+'/InfiniLM','repo'),
            'INFINILM_SCRATCH_ROOT':absolute_posix(scratch,'scratch_root')}


def load_profile(path):
    if path is None:return {}
    raw=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(raw,dict):raise ValueError('Profile must be a JSON object')
    allowed={'schema_version','workspace_root','repo','scratch_root','model','execution','ssh','planner'}
    if set(raw)-allowed or type(raw.get('schema_version')) is not int or raw.get('schema_version')!=1:raise ValueError('Unknown profile fields or schema_version')
    def expand(value):
        if isinstance(value,dict):
            if set(value)&{'password','api_key','token','secret'}:raise ValueError('Use environment references for credentials')
            return {k:expand(v) for k,v in value.items()}
        if isinstance(value,list):return [expand(v) for v in value]
        if not isinstance(value,str):return value
        def replacement(match):
            name=match.group(1)
            if name not in os.environ:raise ValueError('Missing environment variable: '+name)
            return os.environ[name]
        return re.sub(r'\$\{([A-Z_][A-Z0-9_]*)\}',replacement,value)
    profile=expand(raw)
    for key in ['workspace_root','repo','scratch_root','model']:
        if key in profile:absolute_posix(profile[key],key)
    if profile.get('execution','ssh') not in ['ssh','local']:raise ValueError('execution must be ssh or local')
    ssh=profile.get('ssh',{})
    if not isinstance(ssh,dict):raise ValueError('ssh must be an object')
    if set(ssh)-{'host','port','user','proxy'}:raise ValueError('Unknown ssh fields')
    if 'port' in ssh and (type(ssh['port']) is not int or not 0<ssh['port']<65536):raise ValueError('Invalid SSH port')
    planner=profile.get('planner',{})
    if not isinstance(planner,dict):raise ValueError('planner must be an object')
    if set(planner)-{'provider','base_url','model','api_key_env','response_format','max_completion_tokens'}:
        raise ValueError('Unknown planner fields')
    if planner.get('provider','codex_cli') not in ['codex_cli','openai_compatible']:raise ValueError('Unknown planner provider')
    if 'api_key_env' in planner and not re.fullmatch(r'[A-Z_][A-Z0-9_]*',planner['api_key_env']):raise ValueError('Invalid key environment name')
    if 'base_url' in planner:
        url=urlsplit(planner['base_url'])
        if url.scheme not in ['https','http'] or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError('base_url must be an HTTP(S) endpoint without embedded credentials/query')
        if url.scheme=='http' and url.hostname not in ['localhost','127.0.0.1','::1']:
            raise ValueError('Use HTTPS for remote model endpoints')
    if planner.get('response_format','json_schema') not in ['json_schema','json_object']:raise ValueError('Invalid response_format')
    if 'max_completion_tokens' in planner and (type(planner['max_completion_tokens']) is not int or not 256<=planner['max_completion_tokens']<=32768):raise ValueError('Invalid max_completion_tokens')
    return profile


def apply_profile(args,profile):
    defaults={'workspace_root':DEFAULT_ROOT,'repo':None,'scratch_root':'/workspace','model':None,
        'execution':'ssh','host':'ssh.zzai.scnet.cn','port':58222,'user':'acrqap784b.2129458626345881602',
        'proxy':'127.0.0.1:7897','planner_provider':'codex_cli'}
    values={k:profile[k] for k in ['workspace_root','repo','scratch_root','model','execution'] if k in profile}
    values.update(profile.get('ssh',{}));values['planner_provider']=profile.get('planner',{}).get('provider','codex_cli')
    for key,default in defaults.items():
        if getattr(args,key,None) is None:setattr(args,key,values.get(key,default))
    args.planner_config=dict(profile.get('planner',{}),provider=args.planner_provider)
    args.workspace_environment=workspace_env(args.workspace_root,args.repo,args.scratch_root)
    return args
