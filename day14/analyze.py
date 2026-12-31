from pathlib import Path
import argparse
import json
import hashlib
import platform
import numpy as np
import pandas as pd
from .inputs import frozen
from .core import audit, SEED
from .verify import verify


def run(data, root, out, *, synthetic=False, B=2000, plots=True):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose an empty report directory")
    if not synthetic and B != 2000:
        raise ValueError("Use 2000 draws for the historical audit")
    x, y, g, predictions, meta = frozen(data, root, synthetic)
    counts, estimates = audit(x, y, g, predictions, B)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for filename, table in [("counts.csv", counts), ("estimates.csv", estimates)]:
        table.to_csv(out / filename, index=False)
        hashes[filename] = hashlib.sha256((out / filename).read_bytes()).hexdigest()
    summary = counts[counts.field == "Overall"].copy()
    summary["detected_fraction"] = summary.tp / summary.positive
    summary["coverage"] = summary.accepted / summary.n
    summary.to_csv(out / "overall.csv", index=False)
    hashes["overall.csv"] = hashlib.sha256((out / "overall.csv").read_bytes()).hexdigest()
    meta.update(draws=B, seed=SEED, hashes=hashes, age_boundary=40,
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    verify(out, synthetic)
    if plots:
        from .visualize import plot
        plot(out, counts, estimates, synthetic)
    print(summary[["family","policy","accepted","tp","fn","deferred_positive"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/sleep_quality_model_dataset.csv")
    parser.add_argument("--root", default="reports")
    parser.add_argument("--out", default="reports/day14")
    parser.add_argument("--synthetic", action="store_true")
    a = parser.parse_args()
    run(a.data, a.root, a.out, synthetic=a.synthetic)
