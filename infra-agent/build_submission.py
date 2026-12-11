"""Build a local, reviewable competition bundle using an explicit file allowlist."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
import tarfile
import zipfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'deployment'))
from bundle_integrity import sha,verify

def build(data_root,output):
    data_root=Path(data_root);tools=data_root/'offline-tools';agent=data_root/'infra-agent';output=Path(output).resolve()
    if output.exists():raise ValueError('Submission destination already exists')
    output.mkdir(parents=True)
    def copy(source,name):
        if not Path(source).resolve().is_relative_to(data_root.resolve()):raise ValueError('Submission source escapes project data root')
        dest=output/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    # No recursive copy of home directories, runs, .env, caches, or authentication state.
    for path in sorted(agent.glob('*.py')):copy(path,'agent/'+path.name)
    for name in ['README.md','requirements.txt','proposal.schema.json','run.ps1','run.sh','task.example.json','task.feedback-regression.json']:
        copy(agent/name,'agent/'+name)
    for folder in ['deployment','profiles','docs']:
        for path in sorted((agent/folder).rglob('*')):
            if path.is_file() and path.suffix in ['.py','.sh','.md','.json'] and '__pycache__' not in path.parts:
                copy(path,'agent/'+str(path.relative_to(agent)).replace('\\','/'))
    for name in ['infinilm-pinned-sources.tar.gz']:
        copy(tools/name,'engine/'+name)
    previous=tools/'results/qwen3-14b-gateup-validation/20261208T150139.744274753Z'
    agent_run=agent/'runs/20261209T012143.704362Z'
    release=tools/'results/qwen3-14b-attention-release/20261209T050205Z'
    copy(previous/'changes.patch','engine/base.patch')
    copy(agent_run/'attempt-002/changes.patch','engine/agent.patch')
    copy(previous/'source-versions.json','engine/source-versions.json')
    names={'activate_infinilm.sh':'activate.sh','build_infinilm.sh':'build_infinilm.sh',
        'prepare_infinilm_generated_cache.py':'prepare-generated-cache.py','benchmark_qwen_sweep.py':'benchmark_qwen_sweep.py',
        'verify_infinilm.py':'verify_infinilm.py','verify_ninetoothed.py':'verify_ninetoothed.py'}
    for source,dest in names.items():copy(tools/source,'engine/workspace-files/'+dest)
    # The model/ops manifests pin the development run; they do not designate an official contest model.
    copy(previous/'model-manifest.json','engine/development-model-manifest.json')
    catalog=agent_run/'attempt-001/context/ops-bw.json'
    copy(catalog,'engine/workspace-files/ops-bw.json')
    copy(previous/'source-versions.json','engine/workspace-files/source-versions.json')
    environment=tools/'results/configurable-agent-environment/environment.json'
    if not environment.is_file():environment=tools/'results/qwen3-14b-deployment/20261207T125851.773081518Z/benchmarks/tp2/environment.json'
    copy(environment,'engine/workspace-files/environment.json')
    copy(tools/'infinirt-hygon-type-aliases.patch','engine/workspace-files/patches/infinirt-hygon-type-aliases.patch')
    copy(tools/'xmake-v3.1.3.gz.run','dependencies/xmake-v3.1.3.gz.run')
    for path in sorted((tools/'infinilm-wheels').glob('*.whl')):copy(path,'dependencies/wheels/'+path.name)
    for root,label in [(agent_run,'agent-autonomous'),(release,'release-regression')]:
        for name in ['review.tar.gz','review-archive.json','REPORT.md','verdict.json','post-validation.json','local-verification.json']:
            copy(root/name,'evidence/'+label+'/'+name)
    copy(agent/'release-readiness/unit-tests.txt','evidence/release-policy-unit-tests.txt')
    copy(agent/'submission-tests.txt','evidence/configurable-agent-unit-tests.txt')
    copy(agent/'target-tests.log','evidence/linux-controller-tests.log')
    copy(agent/'doctor-readiness.json','evidence/expected-unconfigured-service-readiness.json')
    reproduction=tools/'results/submission-reproduction/latest-local.json'
    rebuild_proof={}
    if reproduction.exists():
        recorded=json.loads(reproduction.read_text(encoding='utf-8'))
        local=Path(recorded['local'])
        if not local.resolve().is_relative_to((tools/'results/submission-reproduction').resolve()):raise ValueError('Unexpected reproduction evidence root')
        rebuild_proof=json.loads((local/'result.json').read_text(encoding='utf-8'))
        for name in ['result.json','source-reproduction-check.json','review.tar.gz','review-archive.json','local-verification.json']:
            copy(local/name,'evidence/source-rebuild/'+name)
    status={'schema_version':1,'created_utc':datetime.now(timezone.utc).isoformat(),
        'submission_status':'DEVELOPMENT_REVIEW_BUNDLE_NOT_FINAL_EDGE_SUBMISSION',
        'official_model_and_edge_target_confirmed':False,'real_api_planner_end_to_end_verified':False,
        'development_model':'Qwen/Qwen3-14B','development_precision':'float32','development_device':'BW TP=2',
        'autonomous_evidence_run':'20261209T012143.704362Z','release_regression_run':'20261209T050205Z',
        'release_decision':'NOT_RELEASED','weights_included':False,'optimized_engine_binaries_included':False,
        'linux_controller_cpu_protocol_verified':True,'source_rebuild_smoke_verified':bool(rebuild_proof.get('passed')),
        'full_sdk_rebuild_in_this_stage':False,
        'baseline_authorship':'base.patch is the pre-existing development starting point; only agent.patch is attributed to the recorded autonomous search.'}
    (output/'SUBMISSION_STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    copy(agent/'docs/SUBMISSION_GUIDE.md','START_HERE.md')
    files={str(p.relative_to(output)).replace('\\','/'):{'bytes':p.stat().st_size,'sha256':sha(p)}
        for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'MANIFEST.json').write_text(json.dumps({'schema_version':1,'files':files},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    verify(output)
    archive=output.with_suffix('.zip')
    if archive.exists():raise ValueError('Submission archive already exists')
    with zipfile.ZipFile(archive,'w') as zip:
        for path in sorted(output.rglob('*')):
            if path.is_file():zip.write(path,str(Path(output.name)/path.relative_to(output)),compress_type=zipfile.ZIP_STORED if path.suffix in ['.gz','.whl'] else zipfile.ZIP_DEFLATED)
    result={'directory':str(output),'archive':str(archive),'files':len(files),'sha256':sha(archive),'bytes':archive.stat().st_size}
    archive.with_suffix('.zip.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,default=HERE.parent)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();print(json.dumps(build(args.data_root,args.output)))
