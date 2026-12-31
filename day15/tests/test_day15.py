import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from day9.demo import generate
from day9.search import choose
from day15.develop import inputs, grid
from day15.runtime import parse, sigmoid, leaf, encode, predict, read_model, NUM, CAT
from day15.freeze import run
from day15.checks import verify


class Unit(unittest.TestCase):
    def test_duplicate_field(self):
        with self.assertRaises(ValueError):
            parse('{"Age":3,"Age":4}')

    def test_zero_margin(self):
        self.assertEqual(sigmoid(0),.5)

    def test_extremes(self):
        self.assertEqual((sigmoid(-9999),sigmoid(9999)),(0,1))

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            sigmoid(float("nan"))

    def test_branch(self):
        nodes = [[0,2,1,2],[.2],[.7]]
        self.assertEqual(leaf(nodes,[2]),.2)
        self.assertEqual(leaf(nodes,[3]),.7)

    def test_cycle(self):
        with self.assertRaises(ValueError):
            leaf([[0,1,0,0]],[1])

    def test_family_grid(self):
        self.assertEqual(len(grid()),19)
        self.assertEqual([c.candidate_id for c in grid() if c.family=="logistic"],
                         ["lr_02","lr_04","lr_06"])

    def test_tie(self):
        rows=[dict(status="COMPLETED",brier=.1,roc_auc=.8,baseline=b,candidate_id=str(b))
              for b in (False,True)]
        self.assertTrue(choose(rows)["baseline"])


class Bundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root=Path(temp.name)
        generate(cls.root/"day8")
        cls.data=cls.root/"day8/synthetic_data.csv"
        cls.out=cls.root/"first"
        cls.pin=run(cls.data,cls.root,cls.out,True)
        cls.m=read_model(cls.out,True,cls.pin)
        cls.row=cls.m["probe"]

    def invalid(self, row):
        with self.assertRaises(ValueError):
            predict(self.m,row)

    def test_all_missing(self):
        for k in self.row:
            self.invalid({j:v for j,v in self.row.items() if j!=k})

    def test_target_rejected(self):
        self.invalid(dict(self.row,Low_Sleep_Quality=1))

    def test_extra(self):
        self.invalid(dict(self.row,identifier=10))

    def test_numeric_types(self):
        for v in [True,None,"36",float("inf"),float("nan")]:
            self.invalid(dict(self.row,Age=v))

    def test_categories(self):
        for k in CAT:
            self.invalid({**self.row,k:"__unseen__"})

    def test_bounds(self):
        for k in NUM:
            lo,hi=self.m["schema"]["bounds"][k]
            self.invalid({**self.row,k:hi+1})
            self.invalid({**self.row,k:lo-1})
            for v in (lo,hi):
                encode(self.m["schema"],{**self.row,k:v})

    def test_order(self):
        self.assertEqual(predict(self.m,self.row),predict(self.m,dict(reversed(self.row.items()))))

    def test_pin(self):
        with self.assertRaises(ValueError):
            read_model(self.out,True,"0"*64)

    def test_wrong_mode(self):
        with self.assertRaises(ValueError):
            read_model(self.out)

    def test_verify(self):
        self.assertEqual(verify(self.out,True,self.pin)["parity"]["decision_mismatches"],0)

    def test_group_audit(self):
        _,y,g,folds,a,_=inputs(self.data,self.root,True)
        self.assertEqual(sorted(np.concatenate([v for t,v in folds])),list(range(len(y))))
        for t,v in folds:
            self.assertFalse(set(g[t])&set(g[v]))
            self.assertEqual(len(set(a[v])),1)

    def test_historical_guard(self):
        with self.assertRaises(ValueError):
            inputs(self.data,self.root,False)

    def test_overwrite(self):
        with self.assertRaises(FileExistsError):
            run(self.data,self.root,self.out,True)

    def test_repeat(self):
        self.assertEqual(run(self.data,self.root,self.root/"second",True),self.pin)

    def test_standard_library(self):
        path=Path(__file__).resolve().parents[1]/"runtime.py"
        output=subprocess.check_output([sys.executable,"-I","-S",str(path),"--synthetic",
                                        "--bundle",str(self.out),"--sha256",self.pin])
        self.assertEqual(json.loads(output),predict(self.m,self.row))

    def test_tamper(self):
        for name in ("model.json","trials.json","selection_folds.csv","probe_expected.json"):
            p=self.out/name
            old=p.read_bytes()
            try:
                p.write_bytes(old+b" ")
                with self.assertRaises(ValueError):
                    verify(self.out,True)
            finally:
                p.write_bytes(old)

    def test_changed_data(self):
        p=self.data
        old=p.read_bytes()
        try:
            p.write_bytes(old.replace(b"Engineer",b"Modified"))
            with self.assertRaises(ValueError):
                inputs(p,self.root,True)
        finally:
            p.write_bytes(old)

    def test_full_parity(self):
        X,_,_,_,_,_=inputs(self.data,self.root,True)
        meta=verify(self.out,True)
        self.assertGreater(meta["parity"]["rows"],len(X))
        self.assertLessEqual(max(meta["parity"]["max_delta"].values()),1e-10)


class PortableDigest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from day8.demo import synthetic_data
        from day8.validation import prepare
        from day15.runtime import digest
        cls.raw = synthetic_data()
        df = prepare(cls.raw)
        cls.lf, cls.crlf = [digest(df.to_csv(index=False, lineterminator=e).encode())
                            for e in ("\n", "\r\n")]

    def test_crlf(self):
        from unittest.mock import patch
        from day15.develop import historical_metadata
        m = {"dataset_sha256":self.lf}
        with patch("day15.develop.data_digest", return_value=self.crlf):
            self.assertEqual(historical_metadata(self.raw,m,self.lf)["dataset_sha256"],self.crlf)
        self.assertEqual(m["dataset_sha256"],self.lf)

    def test_lf(self):
        from unittest.mock import patch
        from day15.develop import historical_metadata
        m = {"dataset_sha256":self.lf}
        with patch("day15.develop.data_digest", return_value=self.lf):
            self.assertEqual(historical_metadata(self.raw,m,self.lf),m)

    def test_changed_content(self):
        from day15.develop import historical_metadata
        with self.assertRaises(ValueError):
            historical_metadata(self.raw.iloc[::-1],{"dataset_sha256":self.lf},self.lf)

    def test_wrong_reference(self):
        from day15.develop import historical_metadata
        with self.assertRaises(ValueError):
            historical_metadata(self.raw,{"dataset_sha256":self.crlf},self.lf)

    def test_other_encoding(self):
        from unittest.mock import patch
        from day15.develop import historical_metadata
        with patch("day15.develop.data_digest", return_value="x"*64):
            with self.assertRaises(ValueError):
                historical_metadata(self.raw,{"dataset_sha256":self.lf},self.lf)
