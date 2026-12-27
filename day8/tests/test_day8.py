"""Unit tests plus end-to-end integration on invented profiles."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from day8.demo import synthetic_data
from day8.validation import (FULL, FEATURES, TARGET, Infeasible, prepare, exact_groups,
                             near_groups, merge_groups, protocol_groups, make_splits,
                             audit_splits, exposure_mask, group_summary, manifest_splits)
from day8.models import MODEL_NAMES, GroupStack, build_model, positive_probability, structure
from day8.benchmark import metrics, pareto, run


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=synthetic_data()
        cls.df=prepare(cls.raw)

    def test_duplicate_removal(self):
        self.assertLess(len(self.df),len(self.raw))
        self.assertFalse(self.df.duplicated(FULL+[TARGET]).any())

    def test_conflicting_labels_retained_and_grouped(self):
        row=self.df.iloc[[0]].copy()
        row[TARGET]=1-row[TARGET]
        df=prepare(pd.concat([self.df,row],ignore_index=True))
        self.assertEqual(len(df),len(self.df)+1)
        groups=exact_groups(df,FULL)
        self.assertEqual(groups[0],groups[-1])

    def test_missing_column(self):
        with self.assertRaises(ValueError): prepare(self.raw.drop(columns=["Age"]))

    def test_missing_values(self):
        d=self.raw.copy(); d.loc[0,"Age"]=np.nan
        with self.assertRaises(ValueError): prepare(d)

    def test_forbidden_target(self):
        with self.assertRaises(ValueError): near_groups(self.df,[TARGET])
        with self.assertRaises(ValueError): build_model("tree",[TARGET])

    def test_target_blind(self):
        d=self.df.copy(); d[TARGET]=1-d[TARGET]
        np.testing.assert_array_equal(near_groups(d,FULL),near_groups(self.df,FULL))

    def test_tolerance_boundary_and_chain(self):
        d=pd.DataFrame({"Sleep Duration":[6,6.2,6.4,7]})
        np.testing.assert_array_equal(near_groups(d,["Sleep Duration"]),[0,0,0,1])

    def test_category_equality(self):
        d=pd.DataFrame({"Gender":["Male","Female"],"Sleep Duration":[6,6]})
        self.assertEqual(len(set(near_groups(d,list(d)))),2)

    def test_partition_merge_chaining(self):
        np.testing.assert_array_equal(merge_groups([0,0,1],[0,1,1]),[0,0,0])

    def test_group_folds_complete_and_repeatable(self):
        g=near_groups(self.df,FULL); y=self.df[TARGET].to_numpy()
        a,b=make_splits(y,g),make_splits(y,g)
        for (tr,va),(tr2,va2) in zip(a,b):
            self.assertFalse(set(g[tr])&set(g[va]))
            np.testing.assert_array_equal(va,va2)
            np.testing.assert_array_equal(tr,tr2)

    def test_invalid_fold_rejected(self):
        with self.assertRaises(Infeasible):
            audit_splits([0,1,0,1],[0,1,0,1],[(np.array([0,1]),np.array([2,3]))])

    def test_infeasible_strict_group(self):
        with self.assertRaises(Infeasible): make_splits([0,1,0,1],[0,0,0,0],2)

    def test_exact_exposure_eliminated(self):
        g=near_groups(self.df,FULL)
        cols=FEATURES["reduced"]
        merged=protocol_groups(self.df,cols,g,"E_exact_inputs")
        for tr,va in make_splits(self.df[TARGET],merged):
            self.assertFalse(exposure_mask(self.df,cols,tr,va).any())

    def test_reference_groups_preserved(self):
        g=near_groups(self.df,FULL)
        new=protocol_groups(self.df,FEATURES["minimal"],g,"F_near_inputs")
        for group in set(g): self.assertEqual(len(set(new[g==group])),1)

    def test_manifest_roundtrip(self):
        y=self.df[TARGET].to_numpy(); g=near_groups(self.df,FULL)
        splits=make_splits(y,g)
        records=[{"profile_id":i,"fold":k} for k,(_,v) in enumerate(splits) for i in v]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"folds.csv"; pd.DataFrame(records).to_csv(p,index=False)
            for (_,a),(_,b) in zip(splits,manifest_splits(p,y,g,5)):
                np.testing.assert_array_equal(a,b)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=prepare(synthetic_data())
        cls.X=cls.df[FULL]; cls.y=cls.df[TARGET].to_numpy()
        cls.g=near_groups(cls.df,FULL)
        cls.tr,cls.va=make_splits(cls.y,cls.g)[0]

    def test_train_only_scaler_and_unseen_category(self):
        model=build_model("logistic", FULL)
        Xtr=self.X.iloc[self.tr]
        model.fit(Xtr,self.y[self.tr])
        scaler=model.named_steps["preprocess"].named_transformers_["numeric"]
        self.assertIsInstance(scaler,StandardScaler)
        numeric_cols=[c for c in FULL if c not in ["Gender","Occupation","BMI Category"]]
        np.testing.assert_allclose(scaler.mean_,Xtr[numeric_cols].mean().to_numpy())
        Xv=self.X.iloc[self.va].copy(); Xv["Occupation"]="Unseen"
        self.assertTrue(np.isfinite(positive_probability(model,Xv)).all())

    def test_all_candidates_probabilities(self):
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model=build_model(name,FULL)
                if name=="group_stacking":
                    model.fit(self.X.iloc[self.tr],self.y[self.tr],self.g[self.tr])
                    self.assertEqual(len(model.inner_audit_),3)
                    self.assertTrue(all(a["group_overlap"]==0 for a in model.inner_audit_))
                else: model.fit(self.X.iloc[self.tr],self.y[self.tr])
                p=positive_probability(model,self.X.iloc[self.va])
                self.assertEqual(len(p),len(self.va))
                self.assertTrue(np.all((p>=0)&(p<=1)))
                self.assertTrue(all(v>=0 for v in structure(model).values()))

    def test_stack_infeasible(self):
        with self.assertRaises(Infeasible):
            GroupStack(FULL).fit(self.X,self.y,np.zeros(len(self.y)))

    def test_fresh_instances(self):
        self.assertIsNot(build_model("logistic",FULL),build_model("logistic",FULL))

    def test_metrics(self):
        m=metrics([0,0,1,1],[0,.1,.9,1])
        self.assertEqual(m["roc_auc"],1)
        self.assertEqual(m["f1"],1)
        self.assertAlmostEqual(m["brier"],.005)
        self.assertEqual(m["tn"]+m["fp"]+m["fn"]+m["tp"],4)

    def test_metrics_reject_invalid(self):
        for y,p in [([0,1],[0,2]),([0,1],[0,np.nan]),([1,1],[0,1])]:
            with self.assertRaises(ValueError): metrics(y,p)

    def test_pareto(self):
        g=pd.DataFrame({"roc_auc":[.8,.9,.7],"brier":[.2,.1,.3],
                        "serialized_bytes_median":[100,200,150]})
        np.testing.assert_array_equal(pareto(g),[True,True,False])

    def test_end_to_end(self):
        from day8.visualize import plot_all
        with tempfile.TemporaryDirectory() as tmp:
            s=run(self.df, tmp, features=("full",),protocols=("D_reference","E_exact_inputs"),
                  models=("logistic","group_stacking"),historical_check=False,synthetic=True,
                  outer_folds=3)
            self.assertEqual(len(s),4)
            o=pd.read_csv(Path(tmp)/"oof_predictions.csv")
            for _,q in o.groupby(["protocol","feature_set","model"]):
                self.assertEqual(len(q),len(self.df))
                self.assertEqual(q.profile_id.nunique(),len(self.df))
                self.assertEqual(int(q.exposed.sum()),0)
            folds=pd.read_csv(Path(tmp)/"fold_assignments.csv")
            for (_,group),q in folds.groupby(["protocol","group"]):
                self.assertEqual(q.fold.nunique(),1)
            c=pd.read_csv(Path(tmp)/"paired_contrasts.csv"); self.assertEqual(len(c),2)
            self.assertTrue((pd.read_csv(Path(tmp)/"stacking_inner_audit.csv").group_overlap==0).all())
            plot_all(tmp)
            self.assertTrue((Path(tmp)/"figures/00_group_feasibility.png").exists())
            self.assertTrue((Path(tmp)/"figures/D_reference__full/04_complexity.png").exists())

    def test_historical_check_rejects_other_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"parity check"):
                run(self.df,tmp)


if __name__=="__main__":
    unittest.main()
