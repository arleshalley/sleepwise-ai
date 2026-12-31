import json
import shutil
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from day14.core import components, interval, partitions, rates, weights, RATES
from day14.inputs import frozen, masks
from day14.analyze import run
from day14.verify import verify
from day14.demo import create


class Unit(unittest.TestCase):
    def setUp(self):
        self.y = np.array([1,1,1,0,0])
        self.p = np.array([.5,.4,.8,.1,.7])
        self.keep = np.array([True,True,False,True,True])
        self.g = np.array([0,0,1,2,3])
        self.count, self.mat = components(self.y,self.p,self.keep)

    def values(self, mask):
        v, n, g = rates(self.mat, mask, self.g, weights(self.g,100))
        return dict(zip(RATES,v[0]))

    def test_threshold(self):
        self.assertTrue(self.count["tp"][0])

    def test_deferred(self):
        self.assertEqual(self.count["deferred_positive"].sum(),1)
        self.assertEqual(self.count["fn"].sum(),1)

    def test_denominators(self):
        d = self.values(self.y>=0)
        self.assertEqual(d["sensitivity"],.5)
        self.assertEqual(d["detection"],1/3)
        self.assertEqual(d["positive_coverage"],2/3)
        self.assertEqual(d["specificity"],.5)
        self.assertEqual(d["risk"],.5)

    def test_no_positives(self):
        self.assertTrue(np.isnan(self.values(self.y==0)["sensitivity"]))

    def test_no_negatives(self):
        self.assertTrue(np.isnan(self.values(self.y==1)["fpr"]))

    def test_none_issued(self):
        d = self.values(~self.keep)
        self.assertEqual(d["detection"],0)
        self.assertTrue(np.isnan(d["risk"]))

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            components(self.y,self.p+1,self.keep)

    def test_shared_weights(self):
        w = weights(self.g,100)
        np.testing.assert_array_equal(w[:,0],w[:,1])
        np.testing.assert_array_equal(w,weights(self.g,100))
        self.assertTrue((w[:,[0,2,3,4]].sum(axis=1)==4).all())

    def test_one_group(self):
        with self.assertRaises(ValueError):
            weights(np.zeros(4),100)

    def test_age_split(self):
        x = pd.DataFrame({"Age":[39,40],"Gender":["A","A"],"BMI Category":["X","Y"],
                          "Occupation":["A","B"]})
        m = {level:mask for field,level,mask in partitions(x) if field=="Age band"}
        self.assertEqual(m["40 and over"].tolist(),[False,True])
        w = weights(self.g,100)
        a = rates(self.mat,np.arange(5)==0,self.g,w)[0]
        b = rates(self.mat,np.arange(5)==1,self.g,w)[0]
        np.testing.assert_array_equal(np.isnan(a),np.isnan(b))

    def test_small_support(self):
        for n,g in [(9,9),(20,4)]:
            self.assertEqual(interval(np.arange(101.),n,g)["status"],"sparse")

    def test_constant(self):
        d = interval(np.zeros(101),20,6)
        self.assertTrue(np.isnan(d["high"]) and d["status"]=="constant")

    def test_few_valid(self):
        v = np.arange(101.)
        v[1:7] = np.nan
        self.assertEqual(interval(v,20,5)["status"],"few_valid")

    def test_percentiles(self):
        d = interval(np.arange(101.)/100,10,5)
        self.assertAlmostEqual(d["low"],.03475)
        self.assertEqual(d["valid"],100)

    def test_ties(self):
        q = pd.DataFrame(dict(entropy=[.5,.5],limit=[.5,.5],low=[.4,.5],high=[.5,.6]))
        d = masks(q,np.ones(2,bool))
        self.assertEqual(d["combined"].tolist(),[False,True])


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)/"synthetic"
        cls.data = create(cls.root)
        cls.out = cls.root/"day14"
        run(cls.data,cls.root,cls.out,synthetic=True,B=100)
        cls.e = pd.read_csv(cls.out/"estimates.csv")

    def test_reports(self):
        verify(self.out,True)

    def test_wrong_mode(self):
        with self.assertRaises(ValueError):
            verify(self.out,False)

    def test_plots(self):
        self.assertEqual(len(list((self.out/"figures").glob("*.png"))),6)

    def test_protect(self):
        with self.assertRaises(FileExistsError):
            run(self.data,self.root,self.out,synthetic=True)

    def test_paired(self):
        e = self.e
        q = e[(e.policy=="agreement") & (e.comparison=="gb_minus_lr") & (e.metric=="risk")]
        self.assertTrue(q.estimate.dropna().eq(0).all())

    def test_complements(self):
        e = self.e
        q = e[(e.field=="Age band") & (e.comparison=="level_minus_rest") &
              (e.metric=="coverage") & (e.policy=="entropy") & (e.family=="logistic")]
        self.assertEqual(len(q),2)
        self.assertAlmostEqual(q.estimate.iloc[0],-q.estimate.iloc[1])

    def test_report_tamper(self):
        d = self.root/"changed"
        shutil.copytree(self.out,d)
        (d/"counts.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError,"Report changed"):
            verify(d,True)

    def tamper(self, column, value):
        file = self.root/"day13/private_oof.csv"
        backup = file.read_bytes()
        try:
            rows = file.read_text().splitlines()
            row = rows[1].split(",")
            row[rows[0].split(",").index(column)] = str(value)
            rows[1] = ",".join(row)
            file.write_text("\n".join(rows)+"\n")
            with self.assertRaises(ValueError):
                frozen(self.data,self.root,True)
        finally:
            file.write_bytes(backup)

    def test_moved_fold(self):
        self.tamper("outer_fold",99)

    def test_changed_group(self):
        self.tamper("group",9999)

    def test_changed_score(self):
        self.tamper("p",-1)

    def test_changed_cutoff(self):
        self.tamper("limit",.999999)
