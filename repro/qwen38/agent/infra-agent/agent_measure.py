"""Trusted measurement entrypoint, outside the model-editable checkout."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

expected = Path(sys.argv.pop(1)).resolve()
provenance_path = Path(sys.argv.pop(1))
import infinilm
import _infinilm
import torch

extension = Path(_infinilm.__file__).resolve()
package = Path(infinilm.__file__).resolve()
assert extension.is_relative_to(expected / 'python'), (extension, expected)
assert package.is_relative_to(expected / 'python'), (package, expected)
maps = Path('/proc/self/maps').read_text()
runtime_paths = sorted({line.split()[-1] for line in maps.splitlines() if 'libinfinilm_runtime.so' in line})
assert len(runtime_paths) == 1 and Path(runtime_paths[0]).resolve().is_relative_to(expected / 'python'), runtime_paths
record = {'package': str(package), 'extension': str(extension), 'runtime': runtime_paths,
    'extension_sha256': hashlib.sha256(extension.read_bytes()).hexdigest(),
    'runtime_sha256': hashlib.sha256(Path(runtime_paths[0]).read_bytes()).hexdigest(),
    'trace_detailed': os.environ.get('INFINI_OPS_TRACE_CALLS_DETAILED'),
    'trace_simple': os.environ.get('INFINI_OPS_TRACE_CALLS')}
record['hardware']={'devices':[{'id':i,'name':torch.cuda.get_device_name(i),
    'total_memory':torch.cuda.get_device_properties(i).total_memory,
    'arch':getattr(torch.cuda.get_device_properties(i),'gcnArchName',None),
    'compute_capability':list(torch.cuda.get_device_capability(i))} for i in range(torch.cuda.device_count())],
    'torch':torch.__version__,'hip':torch.version.hip,'cuda':torch.version.cuda}
record['hardware']['runtime_environment']={k:os.environ.get(k) for k in [
    'NVIDIA_TF32_OVERRIDE','INFINILM_CACHE_MIN_LENGTH','PYTORCH_CUDA_ALLOC_CONF',
    'NCCL_BUFFSIZE','NCCL_NTHREADS','NCCL_MAX_NCHANNELS','NCCL_MIN_NCHANNELS']}
assert record['trace_detailed'] in [None, '0'] and record['trace_simple'] in [None, '0']
provenance_path.write_text(json.dumps(record, indent=2)+'\n')
sys.argv[0] = str(Path(os.environ.get('INFINILM_WORK_ROOT','/root/private_data/infinilm-work'))/'benchmark_qwen_sweep.py')
runpy.run_path(sys.argv[0], run_name='__main__')
