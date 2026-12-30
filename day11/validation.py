"""Pin Days 8–10 identities and reuse already selected models, not new tuning."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from day9.validation import load_verified,manifest_digest,data_digest,select_manifest
from day10.validation import load_inputs,inner_digest,original_inner
from day9.search import candidates

PRIOR={"logistic":"logistic_tuned","gradient_boosting":"gb_tuned"}
EXPECTED={"logistic":["lr_06","lr_04","lr_04","lr_04","lr_04"],
          "gradient_boosting":["gb_13","gb_13","gb_09","gb_12","gb_15"]}
FAMILIES=tuple(PRIOR)
KEYS=["profile_id","group","outer_fold","actual"]
THRESHOLD=.5

def canonical_oof(z,m):
    required=set(KEYS+["probability","candidate_id"])
    if not required<=set(z):raise ValueError("Missing historical OOF columns")
    q=z.sort_values("profile_id").reset_index(drop=True)
    expected=m[["profile_id","group","fold","actual"]].to_numpy()
    if q.profile_id.duplicated().any() or not np.array_equal(q[KEYS].to_numpy(),expected):
        raise ValueError("Historical OOF row/fold identity mismatch")
    p=q.probability.to_numpy(dtype=float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError("Invalid historical probability")
    return q

def validate_day10(d,df,y,g,outer,m,ia,selected,prior,synthetic):
    d=Path(d)
    meta=json.loads((d/"metadata.json").read_text())
    expected=(bool(synthetic),"F_near_inputs","reduced",data_digest(df),manifest_digest(m),inner_digest(ia),len(y),len(set(g)),int(y.sum()),5,3)
    got=tuple(meta.get(k) for k in ("synthetic","protocol","feature_set","dataset_sha256","outer_manifest_sha256","day9_inner_sha256","profiles","groups","positives","outer_folds","middle_folds"))
    if got!=expected:raise ValueError("Day 10 metadata identity mismatch")
    if manifest_digest(select_manifest(pd.read_csv(d/"outer_assignments.csv")))!=manifest_digest(m):
        raise ValueError("Day 10 outer manifest mismatch")
    _,a=original_inner(m,pd.read_csv(d/"day9_inner_assignments.csv"),y,g,outer)
    if inner_digest(a)!=inner_digest(ia):raise ValueError("Day 10 inner membership mismatch")
    rows=pd.read_csv(d/"oof_predictions.csv")
    raw=rows[rows.procedure=="raw_05"]
    if len(raw)!=2*len(y) or set(raw.family)!=set(FAMILIES):raise ValueError("Wrong Day 10 raw procedures")
    if not raw.threshold.eq(THRESHOLD).all() or not raw.calibration.eq("raw").all() or not np.array_equal(raw.prediction.to_numpy(),(raw.probability.to_numpy()>=THRESHOLD).astype(int)):
        raise ValueError("Day 10 reference must be raw with fixed 0.5 threshold")
    result={}
    for family in FAMILIES:
        nine=canonical_oof(prior[prior.model==PRIOR[family]],m)
        ten=canonical_oof(raw[raw.family==family],m)
        if not np.array_equal(nine.candidate_id.to_numpy(),ten.candidate_id.to_numpy()):raise ValueError("Day 9/10 candidate mismatch")
        if np.max(np.abs(nine.probability-ten.probability))>1e-6:raise ValueError("Day 9/10 probability mismatch")
        selected_ids=[]
        for f in range(1,6):
            z=selected[(selected.outer_fold==f)&(selected.model==PRIOR[family])]
            if len(z)!=1:raise ValueError("Missing historical selection")
            cid=z.iloc[0].candidate_id
            if set(ten[ten.outer_fold==f].candidate_id)!={cid}:raise ValueError("Selected candidate inconsistent with OOF")
            allowed={c.candidate_id for c in candidates("grid") if c.family==family}
            if cid not in allowed:raise ValueError("Unknown candidate")
            selected_ids.append(cid)
        if not synthetic and selected_ids!=EXPECTED[family]:raise ValueError("Candidate differs from audited Day 9/10")
        result[family]=dict(day9=nine,day10=ten,ids=selected_ids)
    return result

def verified_inputs(raw,manifest,meta,day9_dir,day10_dir,synthetic=False):
    df,y,g,outer,m,middle,ia,selected,prior=load_inputs(raw,manifest,meta,day9_dir,synthetic)
    references=validate_day10(day10_dir,df,y,g,outer,m,ia,selected,prior,synthetic)
    return df,y,g,outer,m,middle,ia,references
