"""Compare the actual CUDA kernel variants with nonzero, indexed state."""
import ctypes as c
from pathlib import Path
import sys

import torch

lib = c.CDLL(str(Path(sys.argv[1]).resolve()))
probe = lib.probe
probe.argtypes = [c.c_void_p] * 10 + [c.c_size_t, c.c_bool]
probe.restype = c.c_int

torch.manual_seed(916)
for gpu in range(2):
    with torch.cuda.device(gpu):
        device = torch.device("cuda", gpu)
        for n in (17, 128, 1024):
            q, k = [torch.randn(1,n,2,128,device=device,dtype=torch.bfloat16) for _ in range(2)]
            v = torch.randn(1,n,6,128,device=device,dtype=torch.bfloat16)
            g = -torch.rand(1,n,6,device=device,dtype=torch.float32)
            beta = torch.rand_like(g)
            state = torch.randn(3,6,128,128,device=device,dtype=torch.bfloat16)
            indices = torch.tensor([1, 2], device=device,dtype=torch.int32)
            cu = torch.tensor([0,n], device=device,dtype=torch.int32)
            results = []
            for shared in (False, True):
                stack = state.clone()
                output = torch.empty_like(v)
                tmp = torch.empty(6,128,128,device=device,dtype=torch.float32)
                args = [q,k,v,g,beta,stack,indices,cu,output,tmp]
                code = probe(*(t.data_ptr() for t in args),n,shared)
                if code:
                    raise RuntimeError(f"probe failed: CUDA status {code}")
                assert torch.isfinite(output).all() and torch.isfinite(stack).all()
                assert torch.equal(stack[:2],state[:2]), "read slot was changed"
                results.append((output,stack))
            assert all(torch.equal(a,b) for a,b in zip(*results)), (gpu,n)
            print(f"STATE_PROBE_PASS gpu={gpu} tokens={n}",flush=True)
