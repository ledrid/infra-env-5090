"""Small seeded Qwen3 fixture for backend bring-up, not a 14B result."""
import gc
import json
from pathlib import Path
import numpy as np
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from infinilm import _core as core
from infinilm.distributed import DistConfig
from infinilm.modeling_utils import load_model_state_dict_by_file
from benchmark_qwen_sweep import TimedEngine,make_cache,reference_outputs,prefill_logits,generate,sync_engine

torch.set_num_threads(4)
torch.manual_seed(20261210)
torch.backends.cuda.matmul.allow_tf32=False
path=Path('/data/infra-build/nvidia-qwen3-fixture')
config=Qwen3Config(vocab_size=128,hidden_size=256,intermediate_size=512,num_hidden_layers=2,
    num_attention_heads=4,num_key_value_heads=2,head_dim=64,max_position_embeddings=2048,
    tie_word_embeddings=False,bos_token_id=1,eos_token_id=127,attention_dropout=0.)
model=Qwen3ForCausalLM(config).float().eval()
model.save_pretrained(path,safe_serialization=True)
model=model.to('cuda')
cases=[[[2+(i+j)%100 for i in range(17)] for j in range(batch)] for batch in [1,2]]
goldens=[reference_outputs(model,rows,32) for rows in cases]
del model;gc.collect();torch.cuda.empty_cache()
core.set_device(core.device('nvidia'))
engine=TimedEngine(str(path),device=core.device('nvidia'),distributed_config=DistConfig(tp_size=2),cache_config=make_cache(2,17,32)[0],enable_graph_compiling=False)
engine.record_times=False
load_model_state_dict_by_file(engine,str(path),dtype=engine.dtype)
sync_engine(engine)
results=[]
for rows,(expected,tokens) in zip(cases,goldens):
    actual,shape=prefill_logits(engine,rows,32)
    error=float(np.abs(actual-expected).max())
    relative=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    generated=generate(engine,rows,32)['output_token_ids']
    result={'batch':len(rows),'input_tokens':17,'dtype':'float32','tp':2,'max_abs':error,'relative_l2':relative,
        'exact_32_tokens':generated==tokens,'logits_shape':shape,'fixture_only':True}
    print(json.dumps(result),flush=True)
    results.append(result)
    assert error<0.005 and relative<1e-4 and generated==tokens
Path('/data/infra-work/results/nvidia-migration/engine-fixture.json').write_text(json.dumps({'fixture_only':True,'passed':True,'cases':results},indent=2)+'\n')
print('NVIDIA_ENGINE_FIXTURE_PASS',flush=True)
