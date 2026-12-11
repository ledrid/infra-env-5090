"""Multi-attempt execution journal. Native operations are supplied by the worker backend."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import time
import traceback
from loop_state import decide,experiment_key,patch_key,load_memory


def run_job(B,run,resume=False):
    task=json.loads((run/'task.json').read_text())
    ROOT,HOME,SOURCE,ACTIVE=B.ROOT,B.HOME,B.SOURCE,B.ACTIVE
    save,event,manifest=B.save,B.event,B.source_manifest
    locks=[]
    try:
        B.validate_task(task)
        driver=run/('driver-recovery-'+datetime.now(timezone.utc).strftime('%H%M%S%f') if resume else 'driver')
        driver.mkdir();trusted={}
        for file in [HOME/n for n in ['worker.py','execution_loop.py','loop_state.py','agent_measure.py','run_agent.py','proposal.schema.json']]+[ROOT/'benchmark_qwen_sweep.py',ROOT/'activate.sh']:
            shutil.copy2(file,driver/file.name);trusted[str(file)]=B.sha(file)
        save(driver/'manifest.json',trusted)
        for name in ['runtime_config.py','planner_api.py','local_transport.py']:
            file=HOME/name
            if file.exists():shutil.copy2(file,driver/name);trusted[str(file)]=B.sha(file)
        save(driver/'manifest.json',trusted)
        for path in [HOME/'agent.lock',ROOT/'results/qwen-practice/pipeline.lock']:
            path.parent.mkdir(parents=True,exist_ok=True);lock=path.open('a')
            B.fcntl.flock(lock,B.fcntl.LOCK_EX|B.fcntl.LOCK_NB);locks.append(lock)
        production=manifest(SOURCE)
        if resume:
            if production!=json.loads((run/'production_manifest_before.json').read_text()):raise RuntimeError('Production changed; cannot resume')
        else:save(run/'production_manifest_before.json',production)
        active=json.loads(ACTIVE.read_text()) if ACTIVE.exists() else None
        original=Path(active['source']) if active else SOURCE
        if active and not original.resolve().is_relative_to(B.RUNS.resolve()):raise ValueError('Invalid active checkout')
        baseline=run/'baseline'
        if resume:
            if manifest(baseline)!=json.loads((run/'baseline_manifest.json').read_text()):raise RuntimeError('Initial baseline changed')
            before=json.loads((run/'baseline_before.json').read_text())
        else:
            save(run/'initial_active.json',{'source':str(original)})
            B.snapshot(original,baseline);save(run/'baseline_manifest.json',manifest(baseline))
            event(run,'BASELINE_BEFORE');before=B.measure(baseline,run/'baseline-before',task)
            save(run/'baseline_before.json',before)
        history=[json.loads(p.read_text()) for p in sorted(run.glob('attempt-*/outcome.json'))]
        incumbent=baseline;incumbent_manifest=json.loads((run/'baseline_manifest.json').read_text());best=None
        for item in history:
            past=run/f"attempt-{item['attempt']:03d}"
            if item['status']=='KEEP':
                incumbent=Path(item['candidate_source']);incumbent_manifest=json.loads((past/'accepted_manifest.json').read_text())
                best=json.loads((past/'verdict.json').read_text());before=json.loads((past/'candidate_result.json').read_text())
            elif (past/'baseline_after.json').exists():before=json.loads((past/'baseline_after.json').read_text())
        if manifest(incumbent)!=incumbent_manifest:raise RuntimeError('Incumbent changed')
        if resume:
            initial=json.loads((run/'initial_active.json').read_text())['source']
            if str(original) not in {initial,str(incumbent)}:raise RuntimeError('Active checkout changed outside this run')
            if best:save(ACTIVE,{'source':str(incumbent),'run':str(run),'verdict':str(run/f"attempt-{best['attempt']:03d}/verdict.json")})
        def integrity():
            if (run/'abort.json').exists():raise RuntimeError('Controller aborted; no further candidate activation')
            if manifest(SOURCE)!=production:raise RuntimeError('Production source or libraries changed')
            if manifest(baseline)!=json.loads((run/'baseline_manifest.json').read_text()):raise RuntimeError('Initial baseline changed')
            if manifest(incumbent)!=incumbent_manifest:raise RuntimeError('Incumbent changed')
            if any(B.sha(Path(p))!=h for p,h in trusted.items()):raise RuntimeError('Trusted execution scripts changed')
        reason='model_no_further_candidate' if any(r['status']=='STOP' for r in history) else 'attempt_limit'
        start=max([r['attempt'] for r in history],default=0)+1
        if reason=='model_no_further_candidate':start=task['max_attempts']+1
        for number in range(start,task['max_attempts']+1):
            attempt=run/f'attempt-{number:03d}'
            if attempt.exists():
                if not resume:raise RuntimeError('Attempt directory exists')
                attempt.rename(run/('interrupted-'+attempt.name+'-'+datetime.now(timezone.utc).strftime('%H%M%S%f')))
            attempt.mkdir()
            key=experiment_key(task,incumbent_manifest,before['provenance'].get('hardware'));memory=load_memory(HOME/'experiment-memory.jsonl',key)
            B.make_context(run,incumbent,task,before,attempt,history,memory)
            event(run,'NEEDS_PROPOSAL',attempt=number,context=str(attempt/'context.tar.gz'),incumbent=str(incumbent))
            deadline=time.monotonic()+1800
            while not (attempt/'proposal.json').exists():
                if (run/'abort.json').exists():raise RuntimeError('Controller aborted; see abort.json')
                if time.monotonic()>deadline:raise TimeoutError('Model proposal timeout')
                time.sleep(2)
            proposal=json.loads((attempt/'proposal.json').read_text())
            if proposal.get('action')=='stop':
                if proposal.get('edits'):raise ValueError('Stop action cannot contain edits')
                stopped={'attempt':number,'status':'STOP','reason':proposal['hypothesis']}
                save(attempt/'outcome.json',stopped);history.append(stopped)
                reason='model_no_further_candidate';break
            fingerprint=patch_key(proposal)
            outcome={'attempt':number,'baseline_source':str(incumbent),'experiment_key':key,'proposal_fingerprint':fingerprint}
            seen=memory+[r for r in history if r.get('experiment_key')==key]
            candidate=attempt/'candidate';result=None;stage='patch'
            try:
                if any(r.get('proposal_fingerprint')==fingerprint and r.get('reason')!='baseline_drift' for r in seen):raise ValueError('Duplicate candidate for this incumbent/workload; build skipped')
                B.patch_candidate(incumbent,candidate,proposal,task['allowed_files'],attempt)
                stage='build';event(run,'BUILD',attempt=number);B.build_candidate(candidate,attempt,run)
            except Exception as error:
                save(attempt/'failure.json',{'attempt':number,'stage':stage,'error':str(error),'traceback':traceback.format_exc()})
                outcome.update(status='FAILED',stage=stage,error=str(error)[-12000:])
            else:
                if number>1:
                    event(run,'REFRESH_INCUMBENT_BASELINE',attempt=number)
                    before=B.measure(incumbent,attempt/'baseline-before',task)
                    save(attempt/'baseline_before.json',before)
                stage='candidate_measurement'
                try:
                    event(run,'CANDIDATE_CORRECTNESS_AND_PERFORMANCE',attempt=number)
                    result=B.measure(candidate,attempt/'candidate-test',task);save(attempt/'candidate_result.json',result)
                except Exception as error:
                    save(attempt/'failure.json',{'attempt':number,'stage':stage,'error':str(error),'traceback':traceback.format_exc()})
                    outcome.update(status='FAILED',stage=stage,error=str(error)[-12000:])
            integrity()
            if result is not None:
                event(run,'BASELINE_AFTER',attempt=number)
                after=B.measure(incumbent,attempt/'baseline-after',task);save(attempt/'baseline_after.json',after)
                verdict=decide(task,before,result,after)
                if result['provenance']['extension_sha256']==before['provenance']['extension_sha256']:raise RuntimeError('Native extension unchanged')
                integrity()
                verdict.update(attempt=number,run=str(run),source=str(candidate),production_unchanged=True,baseline_unchanged=True,
                    activation_scope='Agent active.json only; original installed engine preserved.')
                save(attempt/'verdict.json',verdict)
                outcome.update(status=verdict['decision'],reason=verdict['reason'],comparisons=verdict['comparisons'],candidate_source=str(candidate))
                if verdict['decision']=='KEEP':save(attempt/'accepted_manifest.json',manifest(candidate))
                before=after
            save(attempt/'outcome.json',outcome)
            with (HOME/'experiment-memory.jsonl').open('a') as f:f.write(json.dumps(dict(outcome,run=str(run)),ensure_ascii=False)+'\n')
            history.append(outcome)
            if outcome['status']=='KEEP':
                incumbent=candidate;incumbent_manifest=manifest(candidate);before=result;best=verdict
                save(ACTIVE,{'source':str(candidate),'run':str(run),'verdict':str(attempt/'verdict.json')})
            event(run,'ITERATION_COMPLETE',attempt=number,decision=outcome['status'],incumbent=str(incumbent))
        integrity()
        final=dict(best) if best else {'decision':'DISCARD','attempt':history[-1]['attempt'] if history else 0,'comparisons':[],
            'run':str(run),'source':str(incumbent),'production_unchanged':True,'baseline_unchanged':True}
        final.update(stop_reason=reason,history=history,best_source=str(incumbent),
            active_source=json.loads(ACTIVE.read_text())['source'] if ACTIVE.exists() else str(SOURCE),
            accepted_attempts=[r['attempt'] for r in history if r['status']=='KEEP'])
        save(run/'verdict.json',final);event(run,'COMPLETE',decision=final['decision'],attempt=final['attempt'],stop_reason=reason)
    except BaseException as error:
        save(run/'failure.json',{'error':str(error),'traceback':traceback.format_exc()});event(run,'FAILED',error=str(error)[-1500:]);raise
    finally:
        for lock in reversed(locks):lock.close()
