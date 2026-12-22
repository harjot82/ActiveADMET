"""Synthetic fixture only. Never interpreted as an experimental result."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import active_admet as al

class TestActiveADMET(unittest.TestCase):
    def test_oracle(self):
        o=al.Oracle([1,2,3]); self.assertEqual(o.reveal([1]).tolist(),[2])
        with self.assertRaises(ValueError): o.reveal([1])
        with self.assertRaises(ValueError): o.reveal([3])
    def test_complete_synthetic_run(self):
        rng=np.random.default_rng(123); n=240
        x=rng.normal(size=(n,8)).astype(np.float32); x[0,3]=np.nan
        bits=rng.integers(0,2,(n,32)).astype(float)
        intersection=bits@bits.T; union=bits.sum(1)[:,None]+bits.sum(1)[None,:]-intersection
        sim=np.divide(intersection,union,out=np.zeros_like(intersection),where=union>0)
        df=pd.DataFrame({"id":[f"TEST_{i}" for i in range(n)],"smiles":[f"fixture_{i}" for i in range(n)],"scaffold":[f"group_{i//10}" for i in range(n)]})
        for e in al.ENDPOINTS: df[e]=2*np.nan_to_num(x[:,0])+rng.normal(size=n)
        cfg=dict(al.CONFIG);cfg.update(initial=10,batch=10,budget=30,seeds=[17,42],n_trees=8,n_jobs=1)
        with tempfile.TemporaryDirectory() as d, patch.object(al,"load_public",return_value=None), patch.object(al,"curate",return_value=(df,x,list(range(n)),{"fixture":"synthetic"})), patch.object(al,"similarity_matrix",side_effect=lambda ids:sim[np.ix_(ids,ids)]), patch.object(al,"version",return_value="synthetic-test-only"):
            out=Path(d)/"synthetic_only"; result=al.run(out,cfg,["LogD"])
            self.assertEqual(len(result),4)
            curve=pd.read_csv(out/"results/learning_curves.csv")
            self.assertEqual(len(curve),24)
            self.assertEqual(set(curve.n_labels),{10,20,30})
            self.assertTrue((out/"figures/01_MAE_learning.png").exists())
            self.assertTrue((out/"sha256.json").exists())
if __name__=="__main__": unittest.main()
