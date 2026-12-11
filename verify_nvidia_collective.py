import json
import ctypes
import os
import torch
import torch.distributed as dist
rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl')
version=ctypes.c_int()
assert ctypes.CDLL('libnccl.so.2').ncclGetVersion(ctypes.byref(version))==0
print(json.dumps({'rank':rank,'nccl_runtime_version':version.value,
    'nccl_compile_headers':torch.cuda.nccl.version()}),flush=True)
for count in [1, 5120, 512 * 5120]:
    x = torch.full((count,), rank + 1., device=f'cuda:{rank}')
    dist.all_reduce(x)
    torch.cuda.synchronize()
    assert torch.equal(x, torch.full_like(x, 3.))
    print(json.dumps({'rank':rank,'elements':count,'all_reduce':'PASS'}),flush=True)
dist.destroy_process_group()
