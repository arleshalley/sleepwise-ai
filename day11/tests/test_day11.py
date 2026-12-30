from pathlib import Path
import json
import shutil
from unittest.mock import patch
import numpy as np
import pandas as pd
import unittest
import tempfile

assert_raises = unittest.TestCase().assertRaises
assert_raises_regex = unittest.TestCase().assertRaisesRegex
from scipy.special import expit
from day8.validation import FEATURES
from day9.demo import generate
from day9.search import candidates, fit_model
from day9.nested import run as run9
from day9.validation import load_verified,data_digest,manifest_digest
from day10.validation import inner_digest
from day11.validation import canonical_oof,verified_inputs
from day11.attribution import (shap_from_values,exact_shap,background_indices,linear_coefficients,
                              coefficient_summary,summarize_shap)
from day11.permutation import block_permutation,pool_importance
from day11.errors import classify,paired_rows,bootstrap,error_tables
from day11.analyze import run
from day11.visualize import plot_all














def paired():
    return pd.DataFrame([dict(family=f,profile_id=i,outer_fold=i//2+1,group=i//2,actual=y,
                              prediction=int(p>=.5),probability=p)
                         for f in ("logistic","gradient_boosting")
                         for i,(y,p) in enumerate(zip([0,1,0,1],[.2,.6,.8,.2]))])






def make_inputs(root):
    raw,man,meta=generate(root/"input")
    df,y,g,outer,m=load_verified(raw,man,meta,True)
    # Small historical candidate grid: actual study uses the complete original grid.
    small=[c for c in candidates() if c.baseline or c.candidate_id=="lr_04"]
    with patch("day9.nested.candidates",return_value=small):
        run9(raw,man,meta,root/"d9",synthetic=True,n_boot=5)
    # Day10 raw-only historical fixture. Full Day10 integration tested separately.
    d9=root/"d9";d10=root/"d10";d10.mkdir()
    prior=pd.read_csv(d9/"oof_predictions.csv")
    q=prior[prior.model.isin(["logistic_tuned","gb_tuned"])].copy()
    q["procedure"]="raw_05";q["calibration"]="raw";q["threshold"]=.5
    q.to_csv(d10/"oof_predictions.csv",index=False)
    shutil.copyfile(d9/"outer_assignments.csv",d10/"outer_assignments.csv")
    shutil.copyfile(d9/"inner_assignments.csv",d10/"day9_inner_assignments.csv")
    ia=pd.read_csv(d10/"day9_inner_assignments.csv")
    info=dict(synthetic=True,protocol="F_near_inputs",feature_set="reduced",dataset_sha256=data_digest(df),
              outer_manifest_sha256=manifest_digest(m),day9_inner_sha256=inner_digest(ia),profiles=len(y),groups=len(set(g)),
              positives=int(y.sum()),outer_folds=5,middle_folds=3)
    (d10/"metadata.json").write_text(json.dumps(info))
    return root,raw,man,meta,df,y,g,outer,m






class UnitTests(unittest.TestCase):
    def test_shap_additive(self):
        np.testing.assert_allclose(shap_from_values([2,5,6,9],2),[3,4])

    def test_shap_interaction(self):
        np.testing.assert_allclose(shap_from_values([0,0,0,6],2),[3,3])

    def test_shap_dummy(self):
        np.testing.assert_allclose(shap_from_values([1,4,1,4],2),[3,0])

    def test_shap_invalid(self):
        with assert_raises(ValueError):shap_from_values([0,1,2],2)

    def test_background_repeat_distinct_training_groups(self):
        g=np.array([1,1,2,2,3,4,5]);tr=np.arange(5)
        a=background_indices(g,tr,5,42);b=background_indices(g,tr,5,42)
        assert set(a)<=set(tr) and len(set(g[a]))==len(a)==3
        np.testing.assert_equal(a,b)

    def test_background_invalid(self):
        with assert_raises(ValueError):background_indices([1,2],[0,0])

    def test_block_permutation(self):
        g=np.array([1,1,2,2,3,4,5,5,5]);d,e=block_permutation(g,5)
        np.testing.assert_equal(d,block_permutation(g,5)[0])
        assert sorted(d)==list(range(len(g)))
        assert e.sum()==6 and np.all(g[d[e]]!=g[e])
        np.testing.assert_equal(d[~e],np.flatnonzero(~e))
        for k in set(g):
            assert len(set(g[d[g==k]]))==1

    def test_no_eligible(self):
        d,e=block_permutation([1,2,2,3,3,3],1)
        np.testing.assert_equal(d,np.arange(6));assert not e.any()

    def test_same_size_singletons(self):
        d,e=block_permutation([1,2,3],1);assert e.all() and not (d==np.arange(3)).any()

    def test_pool_weighting(self):
        rows=[dict(family="x",feature="x",repeat=1,n=4,groups=2,eligible_profiles=2,eligible_groups=1,changed_profiles=2,
                   delta_brier_sum=.4,eligible_delta_sum=.4,group_delta_sum=.2),
              dict(family="x",feature="x",repeat=1,n=2,groups=2,eligible_profiles=0,eligible_groups=0,changed_profiles=0,
                   delta_brier_sum=0,eligible_delta_sum=0,group_delta_sum=0)]
        q,s=pool_importance(rows)
        assert np.isclose(q.iloc[0].delta_brier,.4/6)
        assert np.isclose(s.iloc[0].eligible_delta_brier_mean,.2)
        assert np.isclose(s.iloc[0].group_equal_delta_brier_mean,.05)

    def test_classification_known(self):
        q=classify([0,0,1,1],[.1,.7,.5,.4])
        assert [q[k] for k in ("tn","fp","fn","tp")]==[1,1,1,1]
        assert np.isclose(q["brier"],(.01+.49+.25+.36)/4)

    def test_classification_one_class(self):
        assert np.isnan(classify([0,0],[.1,.8])["roc_auc"])

    def test_classification_bad_probability(self):
        with assert_raises(ValueError):classify([0,1],[.3,1.1])

    def test_paired_bootstrap_identical(self):
        q=bootstrap(paired(),10);d=q[q.comparison=="GB_minus_LR"]
        assert (d[["estimate","lower_95","upper_95"]]==0).all().all()

    def test_pair_tamper(self):
        q=paired();q.loc[0,"actual"]=1
        with assert_raises(ValueError):paired_rows(q)

    def test_subgroup_suppression(self):
        df=pd.DataFrame({"Gender":["M"]*4,"BMI Category":["Normal"]*4,"Occupation":["A"]*4,"Age":[33]*4})
        q=error_tables(paired(),df)
        assert q["subgroup_metrics"].status.eq("insufficient support").all()
        assert q["paired_errors"].profiles.sum()==4

    def test_shap_group_equal_weight(self):
        d=pd.DataFrame([dict(family="x",outer_fold=1,feature="x",profile_id=i,group=g,shap_log_odds=v) for i,(g,v) in enumerate([(1,1),(1,1),(2,7)])])
        _,s=summarize_shap(d)
        assert s.iloc[0].mean_abs_shap==3 and s.iloc[0].group_equal_mean_abs_shap==4

    def test_coefficient_range_and_sign(self):
        rows=[dict(feature="Age",contrast="+10",outer_fold=i,delta_log_odds=v,odds_ratio=np.exp(v)) for i,v in enumerate([-1,0,2])]
        q=coefficient_summary(rows).iloc[0]
        assert (q.folds_negative,q.folds_zero,q.folds_positive)==(1,1,1)
        assert q.sign_agreement_nonzero==.5

class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.inputs=make_inputs(Path(cls.tmp.name))

    def test_canonical_oof_reject_mismatch(self):
        inputs=self.inputs
        root,_,_,_,_,_,_,_,m=inputs
        q=pd.read_csv(root/"d10/oof_predictions.csv").query("family=='logistic'").copy()
        canonical_oof(q,m);q.iloc[0,q.columns.get_loc("group")]+=1000
        with assert_raises(ValueError):canonical_oof(q,m)

    def test_historical_threshold_tamper(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); tmp_path=Path(temp.name)
        inputs=self.inputs
        root,raw,man,meta,*_=inputs;dest=tmp_path/"bad";shutil.copytree(root/"d10",dest)
        q=pd.read_csv(dest/"oof_predictions.csv");q.loc[0,"threshold"]=.6;q.to_csv(dest/"oof_predictions.csv",index=False)
        with assert_raises_regex(ValueError,"fixed 0.5"):verified_inputs(raw,man,meta,root/"d9",dest,True)

    def test_historical_digest_tamper(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); tmp_path=Path(temp.name)
        inputs=self.inputs
        root,raw,man,meta,*_=inputs;dest=tmp_path/"bad";shutil.copytree(root/"d10",dest)
        p=dest/"metadata.json";q=json.loads(p.read_text());q["outer_manifest_sha256"]="bad";p.write_text(json.dumps(q))
        with assert_raises_regex(ValueError,"identity mismatch"):verified_inputs(raw,man,meta,root/"d9",dest,True)

    def test_l1_coefficients_and_exact_shap(self):
        inputs=self.inputs
        _,_,_,_,df,y,g,outer,_=inputs
        X=df[FEATURES["reduced"]];tr,va=outer[0]
        model,_=fit_model(next(c for c in candidates() if c.candidate_id=="lr_04"),X,y,tr)
        bg=background_indices(g,tr,3,42)
        base,phi,z,p=exact_shap(model,X.iloc[va[0]],X.iloc[bg])
        assert len(phi)==9 and np.isclose(base+sum(phi),z) and np.isclose(expit(z),p)
        rows,sparse=linear_coefficients(model,1)
        assert len(sparse)==9 and all(0<=q["nonzero_count"]<=q["encoded_count"] for q in sparse)
        for r in rows:assert np.isclose(r["odds_ratio"],np.exp(r["delta_log_odds"]))
        # Numerical and categorical contrasts must agree with model score differences.
        x=X.iloc[[va[0]]].copy();z0=model.decision_function(x)[0]
        age=next(r for r in rows if r["feature"]=="Age")
        x["Age"]=x["Age"]+10
        assert np.isclose(model.decision_function(x)[0]-z0,age["delta_log_odds"])
        cat=next(r for r in rows if r["feature"]=="Gender")
        xx=pd.concat([X.iloc[[va[0]]]]*2,ignore_index=True);xx["Gender"]=[cat["reference"],cat["level"]]
        zz=model.decision_function(xx)
        assert np.isclose(zz[1]-zz[0],cat["delta_log_odds"])

    def test_end_to_end(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); tmp_path=Path(temp.name)
        inputs=self.inputs
        root,raw,man,meta,*_=inputs;out=tmp_path/"out"
        tabs=run(raw,man,meta,root/"d9",root/"d10",out,synthetic=True,n_boot=5,permutation_repeats=2,background_groups=2)
        n=len(tabs["outer_assignments"])
        assert len(tabs["oof_predictions"])==2*n and len(tabs["shap_values"])==2*n*9
        assert tabs["local_additivity"].additivity_abs_error.max()<1e-8
        assert tabs["parity"].close.all()
        assert (tabs["split_audit"][["group_overlap","exact_exposure","background_valid_group_overlap"]]==0).all().all()
        assert len(list(plot_all(out).glob("*.png")))==7
        with assert_raises(FileExistsError):run(raw,man,meta,root/"d9",root/"d10",out,synthetic=True)

if __name__=="__main__":unittest.main()
