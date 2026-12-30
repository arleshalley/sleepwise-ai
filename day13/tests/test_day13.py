import unittest
import tempfile
import os
from pathlib import Path
import numpy as np
import pandas as pd
from unittest.mock import patch
from day13.core import entropy,cutoff,gate,group_quantile,metrics,day12_mask,conformal,S,T
from day13.analyze import run,aligned,replay
from day13.demo import create
from day13.verify import verify
from day8.validation import REDUCED,CATEGORICAL

class Units(unittest.TestCase):
    def setUp(self):
        self.x=pd.DataFrame({c:["A","B","C"] if c in CATEGORICAL else [2.,4.,6.] for c in REDUCED})
    def test_entropy(self):
        np.testing.assert_allclose(entropy([0,.5,1]),[0,1,0])
    def test_symmetric(self):
        self.assertAlmostEqual(*entropy([.1,.9]))
    def test_invalid(self):
        with self.assertRaises(ValueError):entropy([np.nan])
    def test_target(self):
        with self.assertRaises(ValueError):cutoff([.5],0)
    def test_ties(self):
        self.assertEqual(cutoff([0,.5,.5],.6),1)
    def test_quantile(self):
        self.assertEqual(group_quantile([.3]*12),(.3,12))
    def test_small_group_fallback(self):
        self.assertEqual(group_quantile([.3]*5),(1.,6))
    def test_no_scores(self):
        q=metrics([0,1],[.3,.7],[1,2],[False,False])
        self.assertTrue(np.isnan(q["risk"]) and q["deferred_positive"]==1)
    def test_errors(self):
        q=metrics([0,1],[.5,.4],[1,2],[True,True])
        self.assertEqual((q["fn"],q["fp"],q["risk"]),(1,1,1))
    def test_equal_group(self):
        q=metrics([0,0,1],[0,0,0],[1,1,2],[True]*3)
        self.assertAlmostEqual(q["risk"],1/3)
        self.assertAlmostEqual(q["group_risk"],.5)
    def test_gate_no_call(self):
        with patch("day13.core.positive_probability") as score:
            z=gate(self.x.assign(**{S:np.nan}),None,1)
            score.assert_not_called()
            self.assertTrue(z.issued_probability.isna().all())
    def test_gate_mixed(self):
        self.x.loc[0,T]=np.nan
        self.x.loc[1,"Age"]=np.nan
        with patch("day13.core.positive_probability",return_value=np.array([.5])) as score:
            z=gate(self.x,None,.7)
            self.assertEqual(len(score.call_args.args[1]),1)
            self.assertEqual(z.status.tolist(),["critical_missing","other_missing","uncertain"])
    def test_gate_accept(self):
        with patch("day13.core.positive_probability",return_value=np.array([0,.5,1])):
            self.assertEqual(gate(self.x,None,1).status.tolist(),["accepted"]*3)
    def test_masks_nested(self):
        a,b=[day12_mask(self.x,1,0,t) for t in (.1,.3)]
        self.assertTrue((~a|b).all())
    def test_outage(self):
        q=list(replay(self.x,self.x,1))
        self.assertEqual(len(q),134)
        self.assertTrue(next(x for k,r,x in q if k=="missing_"+S)[S].isna().all())
    def test_alignment(self):
        with self.assertRaises(ValueError):
            aligned(pd.DataFrame(dict(profile_id=[0],actual=[1],group=[2])),np.array([0]),np.array([1]),np.array([4]))
    def test_overlap(self):
        with self.assertRaisesRegex(ValueError,"overlap"):
            conformal(None,self.x,None,np.array([0,1,2,0]),np.arange(3),np.array([3]),1)

class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t=tempfile.TemporaryDirectory()
        cls.addClassCleanup(t.cleanup)
        cls.out=Path(t.name)/"out"
        root=Path(os.environ.get("DAY13_DEMO",str(Path(t.name)/"fixture")))
        if not os.environ.get("DAY13_DEMO"):
            create(root)
        cls.data=root/"day8/synthetic_data.csv"
        cls.root=root
        cls.tables=run(cls.data,root,cls.out,synthetic=True,B=4)
    def test_coverage(self):
        self.assertEqual(len(self.tables["private_oof"]),150)
    def test_reports(self):
        verify(self.out,True)
    def test_mode(self):
        with self.assertRaises(ValueError):verify(self.out,False)
    def test_plots(self):
        self.assertEqual(len(list((self.out/"figures").glob("*.png"))),5)
    def test_protect(self):
        with self.assertRaises(FileExistsError):run(self.data,self.root,self.out,synthetic=True)
    def test_combined(self):
        q=self.tables["selective_summary"].pivot(index="family",columns="policy",values="coverage")
        self.assertTrue((q.combined<=q.entropy).all())
    def test_refits(self):
        self.assertTrue(self.tables["fold_audit"].requested.eq(4).all())
