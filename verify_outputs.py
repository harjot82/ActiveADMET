"""Audit the saved run without re-fitting models. Run from the repository root."""
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

root = Path(__file__).resolve().parent
res = root / "results"
manifest = json.loads((root / "sha256.json").read_text())
for path, digest in manifest.items():
    assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
status = json.loads((root / "run_status.json").read_text())
assert status["status"] == "COMPLETE"
cfg = status["config"]
endpoints = status["endpoints"]
strategies = ["random", "uncertainty", "diversity", "hybrid"]
keys = ["endpoint", "seed", "strategy"]
expected = set(product(endpoints, cfg["seeds"], strategies))
budgets = list(range(cfg["initial"], cfg["budget"] + 1, cfg["batch"]))
s = pd.read_csv(res / "split_assignments.csv.gz")
a = pd.read_csv(res / "acquisitions.csv.gz")
p = pd.read_csv(res / "final_predictions.csv.gz")
c = pd.read_csv(res / "learning_curves.csv")
e = pd.read_csv(res / "paired_efficiency.csv").set_index(keys)
summary = pd.read_csv(res / "summary.csv").set_index(["endpoint", "strategy"])
counts = pd.read_csv(res / "endpoint_split_counts.csv").set_index("endpoint")
assert s.id.is_unique and s.smiles.is_unique
pool, test = s[s.partition == "pool"], s[s.partition == "test"]
assert len(pool) + len(test) == len(s)
assert not set(pool.scaffold) & set(test.scaffold)
assert not set(pool.smiles) & set(test.smiles)
assert not set(a.molecule_id) & set(test.id)
for table in [a,p,c]:
    assert set(table.groupby(keys).groups) == expected
assert len(c) == len(expected) * len(budgets) == status["model_fits"]
initial_sets, rows = {}, []
for endpoint in endpoints:
    pc = pool[pool[endpoint + "_available"]]
    tc = test[test[endpoint + "_available"]]
    assert (len(pc), len(tc), pc.scaffold.nunique(), tc.scaffold.nunique(), 0) == tuple(counts.loc[endpoint])
    pp = p[p.endpoint == endpoint]
    assert pp.groupby("molecule_id")["observed"].nunique().eq(1).all()
    for seed, strategy in product(cfg["seeds"], strategies):
        key = (endpoint,seed,strategy)
        ag = a[(a.endpoint==endpoint)&(a.seed==seed)&(a.strategy==strategy)]
        pg = pp[(pp.seed==seed)&(pp.strategy==strategy)]
        cg = c[(c.endpoint==endpoint)&(c.seed==seed)&(c.strategy==strategy)].sort_values("round")
        assert ag.molecule_id.is_unique and len(ag)==cfg["budget"]
        assert set(ag.molecule_id) <= set(pc.id)
        assert ag.groupby("round").size().tolist()==[cfg["initial"]]+[cfg["batch"]]*(len(budgets)-1)
        start = frozenset(ag[ag["round"]==0].molecule_id)
        assert start==initial_sets.setdefault((endpoint,seed),start)
        assert pg.molecule_id.is_unique and set(pg.molecule_id)==set(tc.id)
        assert cg.n_labels.tolist()==budgets and cg["round"].tolist()==list(range(len(budgets)))
        y, yhat = pg.observed.to_numpy(),pg.predicted.to_numpy()
        mse = np.mean((y-yhat)**2)
        metrics = [np.mean(np.abs(y-yhat)), np.sqrt(mse), 1-mse/np.var(y), spearmanr(y,yhat).statistic]
        np.testing.assert_allclose(metrics, cg.iloc[-1][["MAE","RMSE","R2","Spearman"]].to_numpy(dtype=float), rtol=1e-9, atol=1e-10)
        auc = trapz(cg.MAE, cg.n_labels)/(budgets[-1]-budgets[0])
        r = e.loc[key]
        random = c[(c.endpoint==endpoint)&(c.seed==seed)&(c.strategy=="random")].sort_values("round")
        random_auc = trapz(random.MAE, random.n_labels)/(budgets[-1]-budgets[0])
        improvement = 100*(random_auc-auc)/random_auc
        hit = cg.loc[cg.MAE<=random.MAE.iloc[-1]+1e-12,"n_labels"].min()
        expected_values = [auc,metrics[0],metrics[2],random_auc,random.MAE.iloc[-1],improvement,100*(random.MAE.iloc[-1]-metrics[0])/random.MAE.iloc[-1],hit,budgets[-1]-hit]
        np.testing.assert_allclose(expected_values,r[["normalized_AULC_MAE","final_MAE","final_R2","random_AULC","random_final_MAE","AULC_improvement_pct","final_MAE_improvement_pct","first_budget_at_random_final_MAE","labels_saved_vs_random_budget"]].to_numpy(dtype=float),rtol=1e-9,atol=1e-10,equal_nan=True)
        rows.append([endpoint,seed,strategy,auc,metrics[0],improvement,hit])
r = pd.DataFrame(rows,columns=keys+["auc","final","improvement","hit"])
for key,g in r.groupby(["endpoint","strategy"]):
    np.testing.assert_allclose([g.auc.mean(),g.auc.std(),g.final.mean(),g.final.std(),g.improvement.mean(),g.hit.count()],summary.loc[key].to_numpy(dtype=float),rtol=1e-9,atol=1e-10)
assert c[c["round"]==0].groupby(["endpoint","seed"]).MAE.agg(lambda x: np.ptp(x)).lt(1e-9).all()
report = dict(status="PASS", scope="Post-run audit of submitted Colab files; no model refit or source-data redownload.",
              sha256_files_verified=len(manifest), structures=len(s), pool_structures=len(pool), test_structures=len(test),
              overlapping_structures=0, overlapping_scaffolds=0, test_molecules_acquired=0,
              campaigns=len(expected), learning_curve_rows=len(c), acquisition_rows=len(a), final_prediction_rows=len(p),
              checks=["Exact per-campaign budgets and round counts", "Paired initial molecule sets and initial MAE",
                      "Endpoint-specific acquired and test IDs", "Consistent exported observed labels",
                      "Recomputed final MAE, RMSE, R2 and Spearman for every campaign",
                      "Recomputed AULC, paired efficiency and summary statistics"])
print(json.dumps(report, indent=2))
