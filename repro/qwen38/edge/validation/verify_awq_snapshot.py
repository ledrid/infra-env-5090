"""Verify pinned AWQ files without importing a GPU framework."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
metadata = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
assert metadata["id"] == "derikn/Qwen3.8-27B-AWQ-INT4"
assert metadata["sha"] == "a87d52c2c58e104304a687728121e937b3d4cb61"
total = 0
for entry in metadata["siblings"]:
    name, size = entry["rfilename"], entry["size"]
    assert Path(name).name == name
    path = root / name
    if not path.is_file() or path.stat().st_size != size:
        raise SystemExit(f"Missing or incomplete checkpoint file: {name}")
    digest = entry.get("lfs", {}).get("sha256")
    hasher = hashlib.sha256() if digest else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        while block := f.read(8 << 20):
            hasher.update(block)
    if hasher.hexdigest() != (digest or entry["blobId"]):
        raise SystemExit(f"Checksum mismatch: {name}")
    total += size
    print(f"OK {name}", flush=True)
print(f"AWQ_CHECKPOINT_VERIFIED files={len(metadata['siblings'])} bytes={total}")
