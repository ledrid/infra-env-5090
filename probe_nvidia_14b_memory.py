"""Native FP32 memory bring-up only; no performance or correctness claim."""
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer
from infinilm import _core as core
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file
from benchmark_qwen_sweep import TimedEngine,make_cache,make_ids,prefill_logits,sync_engine
torch.set_num_threads(8)
core.set_device(core.device('nvidia'))
model='/data/infra-work/models/Qwen3-14B-FP32'
engine=TimedEngine(model,device=core.device('nvidia'),distributed_config=DistConfig(tp_size=2),cache_config=make_cache(1,128,32)[0],enable_graph_compiling=False)
engine.record_times=False
load_model_state_dict_by_file(engine,model,dtype=engine.dtype)
sync_engine(engine)
print('MEMORY_AFTER_WEIGHTS',json.dumps([torch.cuda.mem_get_info(i) for i in range(2)]),flush=True)
rows=make_ids(AutoTokenizer.from_pretrained(model,local_files_only=True),2,128)
print('PREFILL_START',flush=True)
actual,shape=prefill_logits(engine,rows,32)
print('NATIVE_PREFILL_FINISHED',shape,flush=True)
