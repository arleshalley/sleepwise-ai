import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from day12.analyze import load,run,parity
from day12.demo import create
from day12.scenarios import cases,impute,shifted,Novelty,REDUCED,S,T
from day12.metrics import scores,intervals,check

class Unit(unittest.TestCase):
    def setUp(self):
        self.x=pd.DataFrame({c:([1.,2.,3.,4.] if c not in ("Gender","Occupation","BMI Category")
                                  else ["A","A","B","C"]) for c in REDUCED})
    def test_clip(self):
        z=shifted(self.x,{S:-5,T:20})
        self.assertTrue(z[S].eq(0).all() and z[T].eq(10).all())
    def test_no_mutation(self):
        original=self.x.copy()
        list(cases(self.x,self.x,1,2))
        pd.testing.assert_frame_equal(original,self.x)
    def test_impute_train_only(self):
        z=impute(self.x,self.x.iloc[[3]],np.ones((1,9),bool))
        self.assertEqual(z[S].iloc[0],2.5)
        self.assertEqual(z.Occupation.iloc[0],"A")
    def test_invalid_mask(self):
        with self.assertRaises(ValueError):
            impute(self.x,self.x,np.zeros((2,2),bool))
    def test_replay(self):
        a=list(cases(self.x,self.x,1,2))
        b=list(cases(self.x,self.x,1,2))
        self.assertEqual(len(a),22)
        for u,v in zip(a,b):
            pd.testing.assert_frame_equal(u[2],v[2])
    def test_distance(self):
        nn=Novelty(self.x,[1,1,2,3])
        self.assertTrue(np.all(nn.score(self.x)[0]==0))
        self.assertGreater(nn.cut,0)
    def test_unknown(self):
        nn=Novelty(self.x,[1,1,2,3])
        _,u,f=nn.score(self.x.assign(Gender="new"))
        self.assertTrue(u.all() and f.all())
    def test_one_group(self):
        with self.assertRaises(ValueError):
            Novelty(self.x,[1]*4)
    def test_no_target(self):
        with self.assertRaises(ValueError):
            shifted(self.x,{"Low_Sleep_Quality":1})
    def test_threshold(self):
        q=scores([0,1],[.5,.5],[.1,.1],[1,2])
        self.assertEqual(q["flip"],1)
        self.assertEqual(q["new_error"],.5)
        self.assertEqual(q["corrected"],.5)
    def test_weighting(self):
        q=scores([0,0,1],[0,0,0],[0,0,1],[1,1,2])
        self.assertAlmostEqual(q["delta_brier"],1/3)
        self.assertEqual(q["group_delta_brier"],.5)
    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            scores([0,1],[.1,.4],[.1,.5],[1,2],[0,1])
    def test_bad_probability(self):
        for v in (np.nan,-.1,1.5):
            with self.assertRaises(ValueError):
                check([v])
    def test_bootstrap(self):
        result=list(intervals([1,1,2],{"same":np.zeros(3)},50))
        self.assertEqual(len(result),2)
        for z in result:
            self.assertEqual(z['lower95'],z['upper95'])
            self.assertEqual(z['estimate'],0)
    def test_threshold_parity(self):
        ref={"day9":pd.DataFrame(dict(probability=[.49999999],prediction=[0]))}
        with self.assertRaises(ValueError):
            parity(np.array([.5]),ref,[0])

class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t=tempfile.TemporaryDirectory()
        cls.addClassCleanup(t.cleanup)
        cls.root=Path(t.name)/"reports"
        if os.environ.get("DAY12_DEMO"):
            shutil.copytree(os.environ["DAY12_DEMO"],cls.root)
        else:
            create(cls.root)
        cls.data=cls.root/"day8/synthetic_data.csv"
        cls.out=cls.root/"day12"
        cls.tabs=run(cls.data,cls.root,cls.out,synthetic=True,repeats=2,n_boot=20)
    def test_fold_parity(self):
        q=self.tabs["parity"]
        self.assertEqual(len(q),10)
        self.assertLessEqual(q.filter(like="max_delta").max().max(),1e-6)
    def test_grid(self):
        z=self.tabs["private_grid"]
        self.assertTrue(((z.low<=z.clean+1e-10)&(z.high>=z.clean-1e-10)).all())
        self.assertEqual(len(z),150)
    def test_coverage(self):
        self.assertEqual(len(self.tabs["scenario_summary"]),36)
        self.assertEqual(len(self.tabs["private_predictions"]),3300)
        self.assertEqual(len(self.tabs["paired_bootstrap"]),108)
    def test_paired(self):
        d=self.tabs["private_predictions"]
        keys=["profile_id","scenario","repeat"]
        cols=["flag","unseen","distance","masked","changed","group","actual"]
        a,b=[q.set_index(keys)[cols].sort_index() for _,q in d.groupby("family")]
        pd.testing.assert_frame_equal(a,b)
    def test_clean(self):
        q=self.tabs["scenario_summary"].query("scenario=='clean'")
        self.assertTrue((q[["delta_brier","flip","train_match_rate"]]==0).all().all())
    def test_figures(self):
        self.assertEqual(len(list((self.out/"figures").glob("*.png"))),6)
    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            run(self.data,self.root,self.out,synthetic=True)
    def test_tamper(self):
        p=self.root/"day11/metadata.json"
        orig=p.read_text()
        try:
            p.write_text(json.dumps(dict(json.loads(orig),threshold=.7)))
            with self.assertRaisesRegex(ValueError,"threshold"):
                load(self.data,self.root,True)
        finally:
            p.write_text(orig)
    def test_real_guard(self):
        with self.assertRaises(ValueError):
            load(self.data,self.root,False)
