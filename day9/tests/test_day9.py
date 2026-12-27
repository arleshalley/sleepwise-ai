"""Software tests on invented data; run alongside Day 5–8 tests."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from day8.validation import FEATURES
from day9.demo import generate
from day9.validation import (load_verified,make_inner,manifest_digest,select_manifest,
                             FEATURE_SET,AUDITED_MANIFEST_SHA256)
from day9.search import candidates,choose,build_candidate,fit_model
from day9.nested import run
from day9.uncertainty import paired_bootstrap


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.raw,cls.manifest,cls.meta=generate(cls.tmp.name)
        cls.df,cls.y,cls.groups,cls.splits,cls.m=load_verified(cls.raw,cls.manifest,cls.meta,True)
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_manifest_digest_order_independent(self):
        self.assertEqual(manifest_digest(self.m),manifest_digest(self.m.sample(frac=1,random_state=2)))

    def test_manifest_digest_changes_with_fold(self):
        m=self.m.copy();m.loc[0,"fold"]=6
        self.assertNotEqual(manifest_digest(self.m),manifest_digest(m))

    def test_actual_mode_requires_actual_metadata(self):
        with self.assertRaisesRegex(ValueError,"Synthetic"):
            load_verified(self.raw,self.manifest,self.meta,False)

    def test_source_hash_rejects_changed_data(self):
        d=self.raw.copy();d.loc[0,"Age"]+=1000
        with self.assertRaisesRegex(ValueError,"hash"):
            load_verified(d,self.manifest,self.meta,True)

    def test_metadata_source_count(self):
        meta=dict(self.meta,source_rows=0)
        with self.assertRaisesRegex(ValueError,"counts"):
            load_verified(self.raw,self.manifest,meta,True)

    def test_missing_outer_profile(self):
        with self.assertRaisesRegex(ValueError,"profile"):
            load_verified(self.raw,self.manifest.iloc[:-1],self.meta,True)

    def test_duplicate_outer_profile(self):
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            load_verified(self.raw,pd.concat([self.manifest,self.manifest.iloc[:1]]),self.meta,True)

    def test_changed_target(self):
        m=self.manifest.copy();m.loc[m.index[0],"actual"]=1-m.iloc[0].actual
        with self.assertRaisesRegex(ValueError,"labels"):
            load_verified(self.raw,m,self.meta,True)

    def test_changed_groups(self):
        m=self.manifest.copy();m["group"]=0
        with self.assertRaisesRegex(ValueError,"partition"):
            load_verified(self.raw,m,self.meta,True)

    def test_exposure_rejected(self):
        m=self.manifest.copy();m.loc[m.index[0],"exposed"]=True
        with self.assertRaisesRegex(ValueError,"exposure"):
            load_verified(self.raw,m,self.meta,True)

    def test_invalid_fold_label(self):
        m=self.manifest.copy();m.loc[m.index[0],"fold"]=99
        with self.assertRaisesRegex(ValueError,"fold labels"):
            load_verified(self.raw,m,self.meta,True)

    def test_outer_fold_preserved(self):
        for j,(tr,va) in enumerate(self.splits,1):
            self.assertTrue(np.all(self.m.fold.to_numpy()[va]==j))
            self.assertFalse(set(self.groups[tr])&set(self.groups[va]))

    def test_inner_isolation_and_coverage(self):
        for tr,va in self.splits:
            inn=make_inner(self.df,self.y,self.groups,tr,va)
            self.assertEqual(len(inn),3)
            np.testing.assert_equal(np.sort(np.concatenate([v for _,v in inn])),np.sort(tr))
            for it,iv in inn:
                self.assertFalse(set(va)&(set(it)|set(iv)))
                self.assertFalse(set(self.groups[it])&set(self.groups[iv]))

    def test_invalid_outer_partition_rejected(self):
        tr,va=self.splits[0]
        with self.assertRaisesRegex(ValueError,"overlaps"):
            make_inner(self.df,self.y,self.groups,np.append(tr,va[0]),va)


class SearchTests(unittest.TestCase):
    def test_search_size_and_baselines(self):
        c=candidates()
        self.assertEqual(len(c),23)
        self.assertEqual(sum(x.baseline for x in c),2)
        self.assertEqual(len({x.candidate_id for x in c}),len(c))

    def test_random_reproducible(self):
        a=candidates("random",2);b=candidates("random",2)
        self.assertEqual(a,b)
        self.assertEqual(len(a),6)

    def test_grid_has_l1_and_l2(self):
        lr=[c for c in candidates() if c.family=="logistic" and not c.baseline]
        self.assertEqual({c.params["regularization"] for c in lr},{"l1","l2"})
        for c in lr:
            self.assertTrue(hasattr(build_candidate(c),"fit"))

    def test_selection_uses_brier_not_outer_metric(self):
        rows=[dict(candidate_id="lr_a",family="logistic",status="COMPLETED",baseline=False,
                   brier=.1,roc_auc=.7,outer_auc=0),
              dict(candidate_id="lr_b",family="logistic",status="COMPLETED",baseline=False,
                   brier=.2,roc_auc=.9,outer_auc=1)]
        self.assertEqual(choose(rows)["candidate_id"],"lr_a")

    def test_auc_tie_break_then_baseline(self):
        rows=[dict(candidate_id="a",family="logistic",status="COMPLETED",baseline=False,brier=.1,roc_auc=.9),
              dict(candidate_id="z",family="logistic",status="COMPLETED",baseline=True,brier=.1,roc_auc=.9)]
        self.assertEqual(choose(rows)["candidate_id"],"z")
        rows[0]["roc_auc"]=.95
        self.assertEqual(choose(rows)["candidate_id"],"a")

    def test_infeasible_candidate_not_chosen(self):
        rows=[dict(candidate_id="a",family="logistic",status="INFEASIBLE",baseline=False),
              dict(candidate_id="b",family="logistic",status="COMPLETED",baseline=True,brier=.1,roc_auc=.9)]
        self.assertEqual(choose(rows)["candidate_id"],"b")


class BootstrapTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([dict(profile_id=i,group=i//2,outer_fold=i//2+1,actual=i%2,
                                  model=name,probability=.8 if i%2 else .2)
                             for name in ["logistic_fixed","logistic_tuned"] for i in range(10)])

    def test_identical_models_zero_deltas(self):
        b=paired_bootstrap(self.fixture(),20)
        self.assertTrue((b[["delta","lower_95","upper_95"]]==0).all().all())
        self.assertTrue((b.accepted_boot==20).all())

    def test_unpaired_result_rejected(self):
        d=self.fixture()
        d.loc[d.index[-1],"group"]=999
        with self.assertRaisesRegex(ValueError,"Unpaired"):
            paired_bootstrap(d,10)


class IntegrationTests(unittest.TestCase):
    def test_end_to_end(self):
        from day9.visualize import plot_all
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            raw,manifest,meta=generate(root/"inputs")
            out=root/"out"
            s=run(raw,manifest,meta,out,search="random",random_n=1,n_boot=20,synthetic=True)
            self.assertEqual(len(s),5)
            o=pd.read_csv(out/"oof_predictions.csv")
            self.assertTrue((o.groupby("model").profile_id.nunique()==meta["profiles"]).all())
            audit=pd.read_csv(out/"inner_audit.csv")
            self.assertEqual(len(audit),15)
            self.assertTrue((audit.group_overlap==0).all())
            self.assertTrue((audit.outer_test_overlap==0).all())
            a=pd.read_csv(out/"inner_assignments.csv")
            m=select_manifest(manifest)
            for f,q in a.groupby("outer_fold"):
                self.assertFalse(set(q.profile_id)&set(m.loc[m.fold==f,"profile_id"]))
                self.assertEqual(q.profile_id.nunique(),len(q))
                self.assertEqual(q.group.nunique(),q.groupby("group").inner_fold.nunique().eq(1).sum())
            selections=pd.read_csv(out/"selected_candidates.csv")
            self.assertEqual(len(selections),25)
            trials=pd.read_csv(out/"inner_trial_scores.csv")
            for f,r in trials.groupby("outer_fold"):
                q=selections[(selections.outer_fold==f)&(selections.model=="family_selected")].iloc[0]
                self.assertEqual(q.candidate_id,choose(r.to_dict("records"))["candidate_id"])
            plot_all(out)
            self.assertTrue((out/"figures/05_paired_uncertainty.png").exists())
            with self.assertRaises(FileExistsError):
                run(raw,manifest,meta,out,synthetic=True)

if __name__=="__main__":unittest.main()
