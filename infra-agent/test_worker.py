"""CPU-only gates: accepting a win, rejecting regressions/noise, patch isolation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import worker

TASK={'cases':['1:512'],'minimum_ttft_improvement':.05,'maximum_decode_regression':.03,'maximum_baseline_drift':.05}

def measurement(ttft=100,decode=10):
    return {'cases':[{'batch_size':1,'input_tokens_per_sequence':512,
        'ttft_ms_median':ttft,'mean_decode_itl_ms_median':decode,
        'ttft_ms_min':ttft*.995,'ttft_ms_max':ttft*1.005}]}

class Gates(unittest.TestCase):
    def test_empty_proposal_rejected(self):
        with self.assertRaises(ValueError):
            worker.patch_candidate(Path('/nonexistent'),Path('/nonexistent'),{'edits':[]},[],Path('/nonexistent'))
    def test_clear_win_kept(self):
        self.assertEqual(worker.decide(TASK,measurement(),measurement(90),measurement(101))['decision'],'KEEP')
    def test_small_gain_discarded(self):
        self.assertEqual(worker.decide(TASK,measurement(),measurement(98),measurement())['decision'],'DISCARD')
    def test_decode_regression_discarded(self):
        self.assertEqual(worker.decide(TASK,measurement(),measurement(80,11),measurement())['decision'],'DISCARD')
    def test_environment_drift_discarded(self):
        self.assertEqual(worker.decide(TASK,measurement(),measurement(80),measurement(110))['decision'],'DISCARD')
    def test_different_workload_rejected(self):
        candidate=measurement(80)
        candidate['cases'][0]['batch_size']=2
        with self.assertRaises(ValueError): worker.decide(TASK,measurement(),candidate,measurement())
    def test_noisy_baseline_requires_larger_gain(self):
        before=measurement()
        before['cases'][0]['ttft_ms_min']=90
        before['cases'][0]['ttft_ms_max']=110
        self.assertEqual(worker.decide(TASK,before,measurement(90),measurement())['decision'],'DISCARD')
    def test_patch_isolated_and_outside_paths_rejected(self):
        with tempfile.TemporaryDirectory(prefix='infra-agent-test-') as directory:
            root=Path(directory)
            source=root/'source'
            for name in ['csrc','python','third_party/json/single_include','third_party/spdlog/include']:
                (source/name).mkdir(parents=True)
            (source/'xmake.lua').write_text('-- unit fixture\n')
            (source/'csrc/a.cpp').write_bytes(b'int f() { return 1; }\r\n')
            original_hash=worker.sha(source/'csrc/a.cpp')
            attempt=root/'attempt'
            attempt.mkdir()
            p={'edits':[{'path':'csrc/a.cpp','old':'return 1','new':'return 2'}]}
            worker.patch_candidate(source,root/'candidate',p,['csrc/a.cpp'],attempt)
            self.assertIn('return 1',(source/'csrc/a.cpp').read_text())
            self.assertIn('return 2',(root/'candidate/csrc/a.cpp').read_text())
            self.assertTrue((attempt/'changes.patch').read_text())
            manifest=json.loads((attempt/'patch_manifest.json').read_text())
            self.assertEqual(manifest['csrc/a.cpp']['before_sha256'],original_hash)
            p['edits'][0]['path']='../outside.cpp'
            with self.assertRaises(ValueError):
                worker.patch_candidate(source,root/'invalid',p,['csrc/a.cpp'],attempt)

if __name__=='__main__': unittest.main()
