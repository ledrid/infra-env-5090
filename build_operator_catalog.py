"""Export provider declarations included by the current generated build sources.

This is source evidence, not a runtime inspection of automatic dispatch.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(os.environ.get('INFINILM_WORK_ROOT','/root/private_data/infinilm-work'))
OPS = ROOT / 'InfiniLM/third_party/InfiniCore/submodules/InfiniOps'
GENERATED = OPS / 'generated'

def build(destination):
    destination.mkdir(parents=True, exist_ok=True)
    selection = json.loads(Path(os.environ.get('INFINILM_OPS_CONFIG',str(ROOT/'ops-bw.json'))).read_text())
    sys.path.insert(0, str(OPS / 'scripts'))
    import generate_wrappers as generator
    cpp_types = {name: generator._op_cpp_type(name) for name in selection}
    headers = set()
    for source in (GENERATED / 'src').glob('operator_call_instantiations_*.cc'):
        for header in re.findall(r'^#include "([^"]+)"', source.read_text(), re.M):
            for base in [OPS / 'src', GENERATED, GENERATED / 'include']:
                path = base / header
                if path.is_file():
                    headers.add(path)
                    break
    providers = {}
    declaration = re.compile(r'class\s+Operator<\s*((?:\w+::)*\w+)\s*,\s*([^,>]+?)(?:\s*,\s*(\d+))?\s*>', re.S)
    for header in sorted(headers):
        backend = 'pytorch' if 'torch' in header.parts else 'native'
        if 'triton' in header.parts: backend = 'triton'
        if 'ninetoothed' in header.parts: backend = 'ninetoothed'
        for match in declaration.finditer(header.read_text()):
            key, device, slot = match.groups()
            key = key.removeprefix('::infini::ops::').removeprefix('infini::ops::')
            providers.setdefault(key, []).append({'implementation': int(slot or 0),
                'device_declaration': device.strip(), 'backend': backend,
                'header': str(header.relative_to(OPS))})
    data = {'operators': [dict(name=name, cpp_name=key.removeprefix('::infini::ops::'),
                providers=providers.get(key.removeprefix('::infini::ops::'), []),
                public_api_only=selection[name].get('public_api_only', False))
                for name, key in cpp_types.items()],
            'evidence': 'Provider declarations included by generated operator_call_instantiations sources; not a runtime provider selection probe.'}
    (destination / 'operator_catalog.json').write_text(json.dumps(data, indent=2)+'\n')
    print('OPERATOR_CATALOG_READY', destination / 'operator_catalog.json', flush=True)
    return data

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=ROOT/'tools/operator-audit')
    build(parser.parse_args().output_dir)
