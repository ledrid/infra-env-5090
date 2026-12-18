"""Whole-model release coverage and conservative ABA gates; no GPU dependencies."""
import math

CHECKS = [(1,127),(1,128),(1,129),(1,511),(1,512),(1,513),
          (1,768),(1,1024),(1,1025),(2,512),(4,512),(1,2048)]
PERF = [(1,128),(1,512),(1,768),(1,1024),(2,512),(1,2048)]
TP1 = [(1,128),(1,512),(1,768),(1,1024)]
PREFIX = [(1,512),(128,512),(256,768),(512,512),(512,768)]
LIMITS = {'max_absolute_error':.005,'relative_l2_error':.0001,
          'check_tokens':32,'warmups':2,'repeats':7,
          'minimum_target_gain':.05,'maximum_regression':.03,'maximum_drift':.05}


def expected_checks(tp):
    return {f'full-b{b}-i{n}' for b,n in (TP1 if tp==1 else CHECKS)} | {
        f'prefix-p{p}-q{q}' for p,q in PREFIX}


def require_checks(data,tp):
    rows=data['checks']; labels=[r['case'] for r in rows]
    if len(set(labels))!=len(labels) or set(labels)!=expected_checks(tp):
        raise ValueError('Incomplete or duplicate release correctness coverage')
    for row in rows:
        errors=row['max_absolute_error_by_row'];relative=row['relative_l2_by_row']
        tokens=row['output_token_ids'];golden=row['reference_token_ids']
        batch=int(row['case'].split('-')[1][1:]) if row['case'].startswith('full-') else 1
        if not (row['passed'] and row['greedy_exact_match'] and tokens==golden
                and len(errors)==len(relative)==len(tokens)==batch
                and all(len(t)==LIMITS['check_tokens'] for t in tokens)
                and all(math.isfinite(x) and 0<=x<=LIMITS['max_absolute_error'] for x in errors)
                and all(math.isfinite(x) and 0<=x<=LIMITS['relative_l2_error'] for x in relative)):
            raise ValueError('Release correctness gate failed: '+row['case'])


def performance_gate(before,candidate,after):
    def keyed(data):
        rows=data['cases'];result={(r['batch'],r['input']):r for r in rows}
        if len(result)!=len(rows) or set(result)!=set(PERF):
            raise ValueError('Incomplete or duplicate release performance coverage')
        for r in rows:
            if any(r.get(k)!=LIMITS[k] for k in ['warmups','repeats']) or r.get('output_tokens')!=LIMITS['check_tokens']:
                raise ValueError('Release timing workload changed')
            for key in ['ttft_ms_median','ttft_ms_min','ttft_ms_max','mean_decode_itl_ms_median']:
                if not math.isfinite(r[key]) or r[key]<=0:raise ValueError('Invalid timing')
            if not r['ttft_ms_min']<=r['ttft_ms_median']<=r['ttft_ms_max']:raise ValueError('Invalid timing range')
        return result
    b,c,a=map(keyed,[before,candidate,after]); comparisons=[]
    for case in PERF:
        x,y,z=b[case],c[case],a[case];t='ttft_ms_median';d='mean_decode_itl_ms_median'
        gain=1-y[t]/min(x[t],z[t]);decode=y[d]/min(x[d],z[d])-1
        drift=max(abs(z[t]/x[t]-1),abs(z[d]/x[d]-1))
        target=case==(1,512)
        noise=max((r['ttft_ms_max']-r['ttft_ms_min'])/r[t] for r in [x,z])
        required=max(LIMITS['minimum_target_gain'],noise)
        failures=[]
        if drift>LIMITS['maximum_drift']:failures.append('baseline_drift')
        if (gain<required if target else gain < -LIMITS['maximum_regression']):
            failures.append('target_ttft_gain' if target else 'ttft_regression')
        if decode>LIMITS['maximum_regression']:failures.append('decode_regression')
        comparisons.append({'case':list(case),'before_ttft_ms':x[t],'candidate_ttft_ms':y[t],
            'after_ttft_ms':z[t],'ttft_improvement_fraction':gain,'decode_regression_fraction':decode,
            'baseline_drift_fraction':drift,'required_gain':required if target else None,'failed_gates':failures})
    status='RETEST_REQUIRED' if any('baseline_drift' in r['failed_gates'] for r in comparisons) else (
        'PASS' if all(not r['failed_gates'] for r in comparisons) else 'FAIL')
    return {'status':status,'comparisons':comparisons,'limits':LIMITS}
