import copy
import unittest
from release_policy import PERF,expected_checks,require_checks,performance_gate

def timings(speed):
    return {'cases':[{'batch':b,'input':n,'ttft_ms_median':speed,'ttft_ms_min':speed-.1,
        'ttft_ms_max':speed+.1,'mean_decode_itl_ms_median':10,'warmups':2,'repeats':7,'output_tokens':32} for b,n in PERF]}

def checks(tp):
    result=[]
    for label in expected_checks(tp):
        batch=int(label.split('-')[1][1:]) if label.startswith('full-') else 1
        result.append({'case':label,'passed':True,'greedy_exact_match':True,
            'max_absolute_error_by_row':[.0001]*batch,'relative_l2_by_row':[.000001]*batch,
            'output_token_ids':[[1]*32 for _ in range(batch)],'reference_token_ids':[[1]*32 for _ in range(batch)]})
    return {'checks':result}

class ReleaseTests(unittest.TestCase):
    def test_partial_results_cannot_release(self):
        c=checks(2);c['checks'].pop()
        with self.assertRaisesRegex(ValueError,'coverage'):require_checks(c,2)
        t=timings(100);t['cases'].pop()
        with self.assertRaisesRegex(ValueError,'coverage'):performance_gate(t,t,t)
    def test_false_pass_flag_cannot_hide_wrong_tokens_or_nan(self):
        for mutation in ['tokens','nan']:
            c=checks(2)
            if mutation=='tokens':c['checks'][0]['output_token_ids'][0][0]=2
            else:c['checks'][0]['max_absolute_error_by_row'][0]=float('nan')
            with self.assertRaises(ValueError):require_checks(c,2)
    def test_timing_workload_cannot_be_shortened(self):
        t=timings(100);c=timings(90);c['cases'][0]['output_tokens']=4
        with self.assertRaisesRegex(ValueError,'workload'):performance_gate(t,c,t)
    def test_expanded_shapes_must_not_regress(self):
        b=timings(100);c=timings(90);a=timings(100)
        c['cases'][2]['ttft_ms_median']=105;c['cases'][2]['ttft_ms_min']=104;c['cases'][2]['ttft_ms_max']=106
        v=performance_gate(b,c,a);self.assertEqual(v['status'],'FAIL')
        self.assertIn('ttft_regression',v['comparisons'][2]['failed_gates'])
    def test_drift_requires_retest_and_gains_use_faster_baseline(self):
        v=performance_gate(timings(100),timings(90),timings(110));self.assertEqual(v['status'],'RETEST_REQUIRED')
        self.assertAlmostEqual(v['comparisons'][1]['ttft_improvement_fraction'],.1)
    def test_complete_finite_results_pass(self):
        for tp in [1,2]:require_checks(checks(tp),tp)
        self.assertEqual(performance_gate(timings(100),timings(90),timings(100))['status'],'PASS')

if __name__=='__main__':unittest.main()
