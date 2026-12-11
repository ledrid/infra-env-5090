"""Matched native workload; NVTX phase ranges for a separate Nsight capture."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from transformers import AutoTokenizer
from infinilm import _core as core
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file
from benchmark_qwen_sweep import TimedEngine, generate, make_cache, make_ids, sync_engine
from trace_infinilm_ops import cached_reference_tokens

class ProfileEngine(TimedEngine):
    capture = False
    def __call__(self,*args,**kwargs):
        if not self.capture:return super().__call__(*args,**kwargs)
        with torch.cuda.nvtx.range(f'FWD|b={self.batch}|i={self.length}|step={self.index}|phase={"prefill" if self.index==0 else "decode"}'):
            result=super().__call__(*args,**kwargs)
        self.index+=1
        return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--reference-run',type=Path,required=True)
    p.add_argument('--cases',nargs='+',default=['1:128','1:512'])
    p.add_argument('--tp',type=int,default=2)
    p.add_argument('--output-tokens',type=int,default=32)
    p.add_argument('--warmups',type=int,default=3)
    p.add_argument('--repeats',type=int,default=7)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    core.set_device(core.device('nvidia'))
    tokenizer=AutoTokenizer.from_pretrained(str(args.model),local_files_only=True)
    engine=ProfileEngine(str(args.model),device=core.device('nvidia'),distributed_config=DistConfig(tp_size=args.tp),
        cache_config=make_cache(1,512,args.output_tokens)[0],enable_graph_compiling=False)
    engine.record_times=False
    load_model_state_dict_by_file(engine,str(args.model),dtype=engine.dtype)
    sync_engine(engine)
    import _infinilm
    extension=Path(_infinilm.__file__).resolve()
    report={'model':str(args.model),'backend':'nvidia','tp':args.tp,'dtype':str(engine.dtype),
        'extension_sha256':hashlib.sha256(extension.read_bytes()).hexdigest(),'profile':args.profile,
        'timing_valid_for_performance_gate':not args.profile,'cases':[]}
    capturing=False
    try:
        for case in args.cases:
            batch,length=map(int,case.split(':'))
            rows=make_ids(tokenizer,batch,length)
            expected=cached_reference_tokens(args.model,args.reference_run,rows,args.output_tokens)
            for _ in range(args.warmups):
                result=generate(engine,rows,args.output_tokens)
                assert result['output_token_ids']==expected
            if args.profile and not capturing:
                torch.cuda.profiler.start();capturing=True
            engine.batch=batch;engine.length=length;engine.capture=args.profile
            runs=[]
            for _ in range(1 if args.profile else args.repeats):
                engine.index=0
                with torch.cuda.nvtx.range(f'CASE|b={batch}|i={length}|o={args.output_tokens}'):
                    result=generate(engine,rows,args.output_tokens)
                assert result['output_token_ids']==expected
                runs.append(result)
            engine.capture=False
            report['cases'].append({'batch':batch,'input_tokens':length,'greedy_exact_match':True,
                'ttft_ms_median':statistics.median(r['ttft_ms'] for r in runs),
                'decode_itl_ms_median':statistics.median(r['mean_decode_itl_ms'] for r in runs),'runs':runs})
            args.output.write_text(json.dumps(report,indent=2)+'\n')
            print('CASE_PASSED',case,report['cases'][-1]['ttft_ms_median'],flush=True)
    finally:
        if capturing:
            sync_engine(engine)
            torch.cuda.profiler.stop()
    report['passed']=True
    args.output.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
