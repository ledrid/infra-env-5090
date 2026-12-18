"""Verify curated submission files; no credentials or model weights are discovered."""
import hashlib
import json
from pathlib import Path,PurePosixPath

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def verify(root):
    root=Path(root).resolve();manifest=json.loads((root/'MANIFEST.json').read_text(encoding='utf-8'))
    for name,info in manifest['files'].items():
        p=PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or '\\' in name:raise ValueError('Unsafe bundle member')
        path=(root/Path(*p.parts)).resolve()
        if not path.is_relative_to(root) or not path.is_file():raise ValueError('Unavailable bundle member: '+name)
        if path.stat().st_size!=info['bytes'] or sha(path)!=info['sha256']:raise ValueError('Bundle integrity mismatch: '+name)
    return len(manifest['files'])
