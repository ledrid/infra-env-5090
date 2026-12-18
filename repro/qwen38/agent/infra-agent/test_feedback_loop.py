"""Deterministic orchestration tests. These do not claim GPU correctness or speedup."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import types
import sys
import unittest
from unittest.mock import patch
from execution_loop import run_job
from loop_state import decide,safe_context_file,trace_scope,experiment_key

TASK={'model':'14b','tp':2,'cases':['1:512'],'output_tokens':32,'check_tokens':32,'warmups':2,'repeats':5,
    'max_attempts':3,'minimum_ttft_improvement':.05,'maximum_decode_regression':.03,'maximum_baseline_drift':.05,
    'allowed_files':['csrc/a.cpp']}

class Backend:
    def __init__(self,root,speeds,proposals):
        self.ROOT=root;self.HOME=root/'agent';self.RUNS=self.HOME/'runs';self.SOURCE=root/'production';self.ACTIVE=self.HOME/'active.json'
        self.HOME.mkdir();self.RUNS.mkdir();self.SOURCE.mkdir();(self.SOURCE/'a').write_text('original')
        for name in ['worker.py','execution_loop.py','loop_state.py','agent_measure.py','run_agent.py','proposal.schema.json']:(self.HOME/name).write_text(name)
        (root/'benchmark_qwen_sweep.py').write_text('trusted');(root/'activate.sh').write_text('trusted')
        self.fcntl=types.SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *x:None)
        self.speeds=speeds;self.proposals=proposals;self.builds=[];self.contexts=[];self.events=[]
    def sha(self,p):return hashlib.sha256(p.read_bytes()).hexdigest()
    def save(self,p,x):p.write_text(json.dumps(x))
    def validate_task(self,t):pass
    def source_manifest(self,p):return {q.name:self.sha(q) for q in p.rglob('*') if q.is_file()}
    def snapshot(self,a,b):shutil.copytree(a,b)
    def make_context(self,run,source,task,before,attempt,history,memory):
        self.contexts.append((source,[h['status'] for h in history],memory));(attempt/'context.tar.gz').write_text('context')
    def event(self,run,state,**kw):
        self.events.append((state,kw));self.save(run/'state.json',{'state':state,**kw})
        if state=='NEEDS_PROPOSAL':self.save(run/f"attempt-{kw['attempt']:03d}/proposal.json",self.proposals[kw['attempt']-1])
    def patch_candidate(self,a,b,proposal,allowed,attempt):self.snapshot(a,b);(b/'a').write_text(proposal['edits'][0]['new'])
    def build_candidate(self,candidate,attempt,run):self.builds.append(candidate);(candidate/'a').write_text((candidate/'a').read_text()+' compiled')
    def measure(self,source,directory,task):
        directory.mkdir()
        text=(source/'a').read_text();speed=self.speeds.get(text,100)
        if isinstance(speed,Exception):raise speed
        case={'batch_size':1,'input_tokens_per_sequence':512,'ttft_ms_median':speed,'ttft_ms_min':speed-.1,'ttft_ms_max':speed+.1,'mean_decode_itl_ms_median':10}
        return {'cases':[case],'directory':str(directory),'correctness':{'passed':True},'provenance':{'extension_sha256':self.sha(source/'a')}}

def proposal(new):return {'action':'propose_patch','edits':[{'path':'csrc/a.cpp','old':'x','new':new}]}

class FeedbackTests(unittest.TestCase):
    def test_native_worker_entry_delegates_with_its_module(self):
        with patch.dict(sys.modules,{'fcntl':types.SimpleNamespace()}):
            import worker
            with patch('execution_loop.run_job',return_value='entry-ok') as delegated:
                self.assertEqual(worker.run_job(Path('run'),True),'entry-ok')
                self.assertIs(delegated.call_args.args[0],worker)
    def execute(self,speeds,proposals):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);b=Backend(Path(tmp.name),speeds,proposals)
        run=b.RUNS/'run';run.mkdir();task=dict(TASK,max_attempts=len(proposals));b.save(run/'task.json',task)
        run_job(b,run);return b,run,json.loads((run/'verdict.json').read_text())
    def test_discard_retries_then_keep_then_preserves_best(self):
        b,run,v=self.execute({'slow compiled':101,'fast compiled':90,'worse compiled':95},[proposal('slow'),proposal('fast'),proposal('worse')])
        self.assertEqual([r['status'] for r in v['history']],['DISCARD','KEEP','DISCARD'])
        self.assertEqual(b.contexts[1][1],['DISCARD']);self.assertEqual(b.contexts[2][0],run/'attempt-002/candidate')
        self.assertEqual(json.loads(b.ACTIVE.read_text())['source'],str(run/'attempt-002/candidate'))
        self.assertEqual(v['decision'],'KEEP');self.assertEqual((b.SOURCE/'a').read_text(),'original')
    def test_duplicate_is_not_rebuilt(self):
        p=proposal('slow');b,run,v=self.execute({'slow compiled':101},[p,p])
        self.assertEqual(len(b.builds),1);self.assertIn('Duplicate',v['history'][1]['error'])
    def test_candidate_failure_is_feedback_not_premature_exit(self):
        b,run,v=self.execute({'broken compiled':RuntimeError('correctness failed'),'fast compiled':90},[proposal('broken'),proposal('fast')])
        self.assertEqual([r['status'] for r in v['history']],['FAILED','KEEP'])
    def test_stop_preserves_accepted_incumbent(self):
        b,run,v=self.execute({'fast compiled':90},[proposal('fast'),{'action':'stop','hypothesis':'No supported next candidate','edits':[]}])
        self.assertEqual(v['decision'],'KEEP');self.assertEqual(v['stop_reason'],'model_no_further_candidate')
    def test_resume_after_keep_preserves_incumbent_and_archives_inflight_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            b=Backend(Path(d),{'fast compiled':90,'worse compiled':95},[proposal('fast'),proposal('worse')]);run=b.RUNS/'run';run.mkdir();b.save(run/'task.json',dict(TASK,max_attempts=2))
            native_event=b.event
            def interrupted(run,state,**kw):
                if state=='NEEDS_PROPOSAL' and kw['attempt']==2:raise RuntimeError('connection interrupted')
                native_event(run,state,**kw)
            b.event=interrupted
            with self.assertRaises(RuntimeError):run_job(b,run)
            b.event=native_event;run_job(b,run,resume=True)
            v=json.loads((run/'verdict.json').read_text());self.assertEqual(v['decision'],'KEEP')
            self.assertEqual([r['status'] for r in v['history']],['KEEP','DISCARD'])
            self.assertTrue(list(run.glob('interrupted-attempt-002-*')))
    def test_trusted_script_mutation_is_fatal(self):
        with tempfile.TemporaryDirectory() as d:
            b=Backend(Path(d),{'fast compiled':90},[proposal('fast')]);run=b.RUNS/'run';run.mkdir();b.save(run/'task.json',dict(TASK,max_attempts=1))
            native_build=b.build_candidate
            def corrupt(*args):native_build(*args);(b.ROOT/'activate.sh').write_text('changed')
            b.build_candidate=corrupt
            with self.assertRaisesRegex(RuntimeError,'Trusted'):run_job(b,run)
            self.assertFalse(b.ACTIVE.exists())
    def test_controller_abort_prevents_candidate_promotion(self):
        with tempfile.TemporaryDirectory() as d:
            b=Backend(Path(d),{'fast compiled':90},[proposal('fast')]);run=b.RUNS/'run';run.mkdir();b.save(run/'task.json',dict(TASK,max_attempts=1))
            native_build=b.build_candidate
            def aborted(*args):native_build(*args);b.save(run/'abort.json',{'reason':'controller stopped'})
            b.build_candidate=aborted
            with self.assertRaisesRegex(RuntimeError,'Controller aborted'):run_job(b,run)
            self.assertFalse(b.ACTIVE.exists())
    def test_planner_reads_requested_snapshot_before_returning_patch(self):
        import run_agent
        with tempfile.TemporaryDirectory() as d:
            local=Path(d);context=local/'attempt-001/context';(context/'sdk').mkdir(parents=True);(context/'sdk/a.h').write_text('actual declaration')
            answers=[{'action':'read_files','files':['sdk/a.h','../secret'],'edits':[]},proposal('fast')]
            calls=[]
            def invoke(*args):
                calls.append(args)
                rounddir=local/'attempt-001'/f'model-round-{len(calls):02d}';rounddir.mkdir()
                return answers[len(calls)-1]
            with patch('run_agent.invoke_model',side_effect=invoke):result=run_agent.plan(None,local,TASK,1,[])
            self.assertEqual(result['action'],'propose_patch');self.assertIn('actual declaration',calls[1][-2])
            self.assertIn('relative evidence',calls[1][-2]);self.assertTrue((local/'attempt-001/proposal.json').exists())
    def test_evidence_and_history_paths_survive_large_sdk_index(self):
        from run_agent import evidence_inventory
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rows=[{'path':f'sdk/src/header-{i:05d}.h','bytes':10} for i in range(3000)]
            rows += [{'path':'history/attempt-001-changes.patch','bytes':100},
                     {'path':'evidence/gpu-kernels.csv','bytes':100}]
            (root/'evidence-index.json').write_text(json.dumps(rows))
            index=json.loads(evidence_inventory(root,1000))
            self.assertEqual(index['files'][0]['path'],'history/attempt-001-changes.patch')
            self.assertEqual(index['files'][1]['path'],'evidence/gpu-kernels.csv')
            self.assertGreater(index['omitted_files'],0)
    def test_drift_is_distinguished_from_code_failure(self):
        def result(ttft):return {'cases':[{'batch_size':1,'input_tokens_per_sequence':512,'ttft_ms_median':ttft,'ttft_ms_min':ttft,'ttft_ms_max':ttft,'mean_decode_itl_ms_median':10}]}
        v=decide(TASK,result(100),result(80),result(120))
        self.assertEqual(v['decision'],'DISCARD');self.assertEqual(v['reason'],'baseline_drift')
    def test_read_paths_and_line_ranges(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'sdk').mkdir();(root/'sdk/a.h').write_text('one\ntwo\nthree')
            self.assertEqual(safe_context_file(root,'sdk/a.h#L2-L3'),'two\nthree')
            for name in ['../secret','/secret','sdk/../../secret','history\\secret','sdk/'+'a'*2000]:
                with self.assertRaises(ValueError):safe_context_file(root,name)
    def test_provenance_and_shape_are_required(self):
        c={'model':'14b','tp':2,'batch_size':1,'input_tokens':128,'output_tokens':32,'engine':{'extension_sha256':'a'}}
        scope=trace_scope(c,TASK,{'extension_sha256':'a'});self.assertFalse(scope['usable_for_current_workload'])
        self.assertIn('different_input_shape',scope['reasons'])
    def test_memory_scope_changes_with_threshold_and_incumbent(self):
        first=experiment_key(TASK,{'a':'old'});self.assertNotEqual(first,experiment_key(TASK,{'a':'new'}))
        self.assertNotEqual(first,experiment_key(dict(TASK,minimum_ttft_improvement=.01),{'a':'old'}))
    def test_historical_bw_trace_rejected_for_nvidia(self):
        c={'model':TASK['model'],'tp':2,'batch_size':1,'input_tokens':512,
           'output_tokens':32,'engine':{'extension_sha256':'same'}}
        scope=trace_scope(c,dict(TASK,backend='nvidia'),{'extension_sha256':'same'})
        self.assertFalse(scope['usable_for_current_workload'])
        self.assertIn('different_backend',scope['reasons'])
        self.assertNotEqual(experiment_key(TASK,{}),experiment_key(dict(TASK,backend='nvidia'),{}))

if __name__=='__main__':unittest.main()
