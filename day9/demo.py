"""Create a synthetic test-only Day 8-compatible dataset and manifest; never real data."""
from pathlib import Path
import argparse
import json
import pandas as pd
from day8.demo import synthetic_data
from day8.validation import prepare, near_groups, FULL, TARGET, group_summary, make_splits, FEATURES, exposure_mask
from .validation import PROTOCOL,FEATURE_SET,SEED,OUTER_FOLDS,data_digest,strict_groups


def generate(out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use an empty synthetic input directory")
    raw=synthetic_data()
    df=prepare(raw)
    # Round-trip the raw CSV before hashing so CLI reads exactly the same floats.
    raw.to_csv(out/"synthetic_data.csv",index=False)
    raw=pd.read_csv(out/"synthetic_data.csv")
    df=prepare(raw)
    y=df[TARGET].to_numpy()
    groups=strict_groups(df)
    splits=make_splits(y,groups,OUTER_FOLDS,SEED)
    rows=[]
    for f,(tr,va) in enumerate(splits,1):
        for ix,ex in zip(va,exposure_mask(df,FEATURES[FEATURE_SET],tr,va)):
            rows.append(dict(protocol=PROTOCOL,feature_set=FEATURE_SET,profile_id=int(ix),
                             group=int(groups[ix]),fold=f,actual=int(y[ix]),exposed=bool(ex)))
    pd.DataFrame(rows).to_csv(out/"fold_assignments.csv",index=False)
    meta=dict(synthetic=True,dataset_sha256=data_digest(df),source_rows=len(raw),profiles=len(df),
              positives=int(y.sum()),outer_folds=OUTER_FOLDS,seed=SEED,
              historical_check=False,reference_group_summary=group_summary(y,near_groups(df,FULL)))
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    return raw,pd.DataFrame(rows),meta


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="reports/day9_synthetic_inputs")
    generate(p.parse_args().out)
