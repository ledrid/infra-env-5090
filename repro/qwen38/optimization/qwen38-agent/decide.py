"""Apply the predeclared performance gate to ABBA trial data."""
import json
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
groups = {}
for label in ("baseline", "candidate"):
    rows = [r for run in (1, 2) for r in json.loads((root / f"{label}-{run}.json").read_text())]
    groups[label] = {}
    for size in (128, 1024):
        samples = [r for r in rows if r["input"] == size]
        assert len(samples) == 6
        groups[label][size] = {
            "ttft_ms": median(r["ttft_ms"] for r in samples),
            "itl_ms": median(t for r in samples for t in r["itl_ms"]),
            "total_ms": median(r["total_ms"] for r in samples),
        }
a,b = groups["baseline"],groups["candidate"]
gain = 1 - b[1024]["ttft_ms"] / a[1024]["ttft_ms"]
regression = {
    "ttft_128": b[128]["ttft_ms"] / a[128]["ttft_ms"] - 1,
    **{f"itl_{n}": b[n]["itl_ms"] / a[n]["itl_ms"] - 1 for n in (128, 1024)},
}
accepted = gain >= 0.05 and all(x <= 0.03 for x in regression.values())
result = {
    "decision": "KEEP_CANDIDATE" if accepted else "REJECT_CANDIDATE",
    "ttft_1024_gain": gain, "regression": regression, "measurements": groups,
    "required_gain": 0.05, "maximum_regression": 0.03,
}
(root / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
