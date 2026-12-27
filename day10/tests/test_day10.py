import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from day9.demo import generate
from day9.nested import run as run9
from day9.search import candidates
from day9.validation import load_verified,make_inner
from day10.calibration import Calibrator,check_prob,choose_calibration,select_threshold,threshold_scores,GRID
from day10.metrics import reliability,probability_metrics,classification,decision_curve,calibration_regression,bootstrap
from day10.validation import original_inner,inner_digest,plan,load_inputs,feasible_splits
from day10.nested import run

class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.p=np.array([0,.1,.3,.6,.7,1.])
        self.y=np.array([0,1,0,1,0,1])
    def test_raw_identity(self):
        np.testing.assert_equal(Calibrator("raw").fit(self.p,self.y).predict(self.p),self.p)
    def test_sigmoid_monotone(self):
        c=Calibrator("sigmoid").fit(self.p,self.y)
        q=c.predict(np.linspace(0,1,100))
        self.assertTrue(np.all(np.diff(q)>=-1e-12) and np.isfinite(q).all())
        self.assertGreaterEqual(c.b,0)
    def test_isotonic_monotone_bounds(self):
        c=Calibrator("isotonic").fit(self.p[1:-1],self.y[1:-1])
        q=c.predict(np.linspace(0,1,100))
        self.assertTrue(np.all(np.diff(q)>=-1e-12) and np.all((q>=0)&(q<=1)))
    def test_constant_calibration(self):
        for m in ("sigmoid","isotonic"):
            q=Calibrator(m).fit(np.full(6,.5),self.y).predict(np.array([.5]))
            self.assertAlmostEqual(q[0],.5,places=5)
    def test_invalid_probability(self):
        for p in ([np.nan],[1.1],[-.1],[]):
            with self.assertRaises(ValueError):check_prob(p)
    def test_one_class(self):
        with self.assertRaises(ValueError):Calibrator("sigmoid").fit([.2,.5],[0,0])
    def test_unfitted(self):
        with self.assertRaises(RuntimeError):Calibrator("raw").predict(self.p)
    def test_selection_tie_identity(self):
        name,_=choose_calibration(self.y,{k:self.p for k in ("raw","sigmoid","isotonic")})
        self.assertEqual(name,"raw")
    def test_selection_min_brier(self):
        name,_=choose_calibration(self.y,{"raw":self.p,"sigmoid":self.y,"isotonic":1-self.y})
        self.assertEqual(name,"sigmoid")
    def test_threshold_tie_near_half(self):
        t,r=select_threshold(np.array([0,1]),np.array([0,1]))
        self.assertEqual(t,.5);self.assertEqual(len(r),17)
    def test_threshold_maximum(self):
        t,r=select_threshold(self.y,self.p)
        self.assertAlmostEqual(threshold_scores(self.y,self.p,t)["balanced_accuracy"],max(x["balanced_accuracy"] for x in r))

class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.y=np.array([0,1,0,1]); self.p=np.array([0,.5,.25,1.])
    def test_reliability_counts_endpoints(self):
        r=reliability(self.y,self.p)
        self.assertEqual(r.n.sum(),4);self.assertEqual(r.iloc[-1].n,1)
    def test_exact_brier(self):
        q=probability_metrics(self.y,self.p)
        self.assertAlmostEqual(q["brier"],brier_score_loss(self.y,self.p))
        self.assertAlmostEqual(q["binned_brier"]+q["binning_residual"],q["brier"])
    def test_binned_decomposition(self):
        q=probability_metrics([0,1,0,1],[.11,.19,.12,.18])
        self.assertAlmostEqual(q["binned_brier"],.25+(.15-.5)**2)
        self.assertNotAlmostEqual(q["brier"],q["binned_brier"])
    def test_perfect_classification(self):
        q=classification(self.y,self.y)
        self.assertEqual(q["f1"],1)
        self.assertEqual(q["balanced_accuracy"],1)
    def test_decision_curve_known(self):
        q=decision_curve([0,1,0,1],[.1,.8,.7,.9],[.5]).iloc[0]
        self.assertAlmostEqual(q.net_benefit,.25)
        self.assertAlmostEqual(q.treat_all,0)
    def test_calibration_separation(self):
        q=calibration_regression([0,0,1,1],[.1,.2,.8,.9])
        self.assertTrue(np.isnan(q["calibration_slope"]))
    def test_calibration_constant(self):
        q=calibration_regression([0,1,0,1],[.4]*4)
        self.assertEqual(q["slope_status"],"constant score")
    def test_bootstrap_pair_same_predictions(self):
        rows=[]
        for proc in ("raw_05","selected_05","selected_adaptive"):
            for i,(y,p) in enumerate(zip(self.y,self.p)):
                rows.append(dict(family="logistic",procedure=proc,profile_id=i,group=i//2,outer_fold=i//2,
                                 actual=y,probability=p,prediction=int(p>=.5)))
        q=bootstrap(pd.DataFrame(rows),10)
        self.assertTrue((q.delta==0).all() and (q.lower_95==0).all())

class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.raw,cls.man,cls.meta=generate(Path(cls.tmp.name)/"in")
        cls.df,cls.y,cls.g,cls.outer,cls.m=load_verified(cls.raw,cls.man,cls.meta,True)
        rows=[]
        for f,(tr,va) in enumerate(cls.outer,1):
            for j,(_,v) in enumerate(make_inner(cls.df,cls.y,cls.g,tr,va),1):
                rows.extend(dict(outer_fold=f,inner_fold=j,profile_id=i,group=cls.g[i],actual=cls.y[i]) for i in v)
        cls.a=pd.DataFrame(rows)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_inner_manifest(self):
        inner,a=original_inner(self.m,self.a,self.y,self.g,self.outer)
        self.assertEqual(len(inner),5);self.assertEqual(inner_digest(a),inner_digest(a.sample(frac=1,random_state=1)))
    def test_inner_tamper(self):
        a=self.a.copy();a.loc[0,"group"]+=999
        with self.assertRaises(ValueError):original_inner(self.m,a,self.y,self.g,self.outer)
    def test_inner_duplicate(self):
        with self.assertRaises(ValueError):original_inner(self.m,pd.concat([self.a,self.a.iloc[:1]]),self.y,self.g,self.outer)
    def test_inner_missing(self):
        with self.assertRaises(ValueError):original_inner(self.m,self.a.iloc[1:],self.y,self.g,self.outer)
    def test_preflight_scope(self):
        inner,_=original_inner(self.m,self.a,self.y,self.g,self.outer)
        _,audit,mem=plan(self.y,self.g,self.outer,inner,self.df)
        self.assertEqual(len(audit),155);self.assertTrue((audit.group_overlap==0).all())
        for _,q in mem.groupby("audit_id"):
            self.assertFalse(set(q[q.role=="train"].group)&set(q[q.role=="valid"].group))
    def test_seed_repeat(self):
        a,s=feasible_splits(self.y,self.g,self.outer[0][0],3);b,t=feasible_splits(self.y,self.g,self.outer[0][0],3)
        self.assertEqual(s,t)
        np.testing.assert_equal(a[0][1],b[0][1])
    def test_infeasible_groups(self):
        with self.assertRaises(Exception):feasible_splits(np.array([0,1]),np.array([0,1]),np.arange(2),3)

class IntegrationTest(unittest.TestCase):
    def test_end_to_end_small_grid(self):
        # Reduced test grid only; full 23-candidate synthetic CLI tested separately.
        small=[c for c in candidates() if c.baseline]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);raw,man,meta=generate(p/"input")
            with patch("day9.nested.candidates",return_value=small):
                run9(raw,man,meta,p/"d9",synthetic=True,n_boot=5)
            with patch("day10.nested.candidates",return_value=small):
                summary=run(raw,man,meta,p/"d9",p/"d10",synthetic=True,n_boot=5)
            self.assertEqual(len(summary),10)
            parity=pd.read_csv(p/"d10/day9_parity.csv");self.assertTrue(parity.close.all())
            oof=pd.read_csv(p/"d10/oof_predictions.csv")
            for _,z in oof.groupby(["family","procedure"]):self.assertEqual(z.profile_id.nunique(),len(man))
            a=oof[oof.procedure=="selected_05"].sort_values(["family","profile_id"])
            b=oof[oof.procedure=="selected_adaptive"].sort_values(["family","profile_id"])
            np.testing.assert_equal(a.probability.to_numpy(),b.probability.to_numpy())
            self.assertEqual(json.loads((p/"d10/metadata.json").read_text())["base_refits"],130)
            from day10.visualize import plot_all
            plot_all(p/"d10");self.assertEqual(len(list((p/"d10/figures").glob("*.png"))),6)
            with self.assertRaises(FileExistsError):run(raw,man,meta,p/"d9",p/"d10",synthetic=True,n_boot=5)

if __name__=="__main__":unittest.main()
