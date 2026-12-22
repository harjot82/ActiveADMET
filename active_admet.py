"""ActiveADMET: retrospective, pool-based active learning on experimental ADME labels."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import rankdata, spearmanr

REPO = "openadmet/openadmet-expansionrx-challenge-data"
REVISION = "6b898ccc43d10d25b230fb09e22a6e30c30022b5"
ENDPOINTS = {"LogD":"dimensionless", "KSOL":"µM", "HLM CLint":"mL/min/kg",
             "Caco-2 Permeability Papp A>B":"10⁻⁶ cm/s"}
EXPECTED = dict(zip(ENDPOINTS, [5039,5128,3759,2157]))
STRATEGIES = ["random","uncertainty","diversity","hybrid"]
DESCRIPTORS = ["MolWt","MolLogP","TPSA","NumHDonors","NumHAcceptors","NumRotatableBonds",
               "RingCount","NumAromaticRings","FractionCSP3","HeavyAtomCount","NumHeteroatoms",
               "MolMR","LabuteASA","BertzCT","BalabanJ","Chi0v","Chi1v","HallKierAlpha","Kappa1","Kappa2"]
CONFIG = dict(initial=50,batch=25,budget=500,seeds=[17,42,73,101,149],
              split_seed=2026,n_trees=64,n_jobs=2,radius=2,fp_bits=1024,
              hybrid_uncertainty_weight=0.5)

def dump(obj, path):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_public():
    from datasets import load_dataset
    # Only original training partition is used; original challenge test is untouched.
    ds = load_dataset(REPO,"default",split="train",revision=REVISION)
    raw = ds.to_pandas()
    assert set(["SMILES", *ENDPOINTS]).issubset(raw.columns), raw.columns.tolist()
    return raw

def curate(raw):
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    def canonical(s):
        m = Chem.MolFromSmiles(s) if isinstance(s,str) and s.strip() else None
        return Chem.MolToSmiles(m,isomericSmiles=True) if m is not None and m.GetNumAtoms() else None
    frame=raw[["SMILES",*ENDPOINTS]].copy()
    frame["smiles"]=frame.SMILES.map(canonical)
    for e in ENDPOINTS:
        frame[e]=pd.to_numeric(frame[e],errors="coerce").replace([np.inf,-np.inf],np.nan)
    valid=frame.dropna(subset=["smiles"])
    df=valid.groupby("smiles",as_index=False)[list(ENDPOINTS)].median()
    df["id"]=[f"M{i:05d}" for i in range(len(df))]
    df["scaffold"]=df.smiles.map(lambda s: MurckoScaffold.MurckoScaffoldSmiles(smiles=s) or "ACYCLIC")
    audit={"source_rows":len(raw),"invalid_smiles":len(frame)-len(valid),
           "duplicate_rows_merged":len(valid)-len(df),"unique_structures":len(df),
           "labels":{e:int(df[e].notna().sum()) for e in ENDPOINTS},
           "previous_audit_expected":EXPECTED,"matches_previous_counts":all(int(df[e].notna().sum())==EXPECTED[e] for e in ENDPOINTS)}
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=CONFIG["radius"],fpSize=CONFIG["fp_bits"],includeChirality=True)
    desc=[]; bits=[]; fps=[]
    for s in df.smiles:
        mol=Chem.MolFromSmiles(s)
        vals=[]
        for name in DESCRIPTORS:
            try: vals.append(float(getattr(Descriptors,name)(mol)))
            except Exception: vals.append(np.nan)
        desc.append(vals); fp=gen.GetFingerprint(mol); fps.append(fp)
        bits.append(gen.GetFingerprintAsNumPy(mol))
    x=np.column_stack([desc,bits]).astype(np.float32)
    x[~np.isfinite(x)]=np.nan
    return df,x,fps,audit

def fixed_split(df, seed):
    # Shared structure/scaffold partition across endpoints. No property values used.
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=seed).split(df,groups=df.scaffold))
    assert not set(train)&set(test)
    assert not set(df.scaffold.iloc[train])&set(df.scaffold.iloc[test])
    assert not set(df.smiles.iloc[train])&set(df.smiles.iloc[test])
    return train,test

def similarity_matrix(fps):
    from rdkit import DataStructs
    # Only acquisition-pool fingerprints; test molecules never enter this matrix.
    n=len(fps); out=np.empty((n,n),dtype=np.float32)
    for i,fp in enumerate(fps): out[i]=DataStructs.BulkTanimotoSimilarity(fp,fps)
    return out

def ranks(v):
    # Average ranks for ties, rescaled to [0,1].
    return (rankdata(v,method="average")-1)/max(len(v)-1,1)

def choose_batch(strategy, candidates, labelled, uncertainty, sim, k, rng, weight=.5):
    """Scores only pool features, similarities and tree disagreement, never labels."""
    candidates=np.asarray(candidates,dtype=int)
    assert k<=len(candidates) and not set(candidates)&set(labelled)
    if strategy=="random":
        return rng.choice(candidates,size=k,replace=False),np.full(k,np.nan)
    if strategy=="uncertainty":
        order=np.argsort(-uncertainty[candidates],kind="stable")[:k]
        selected=candidates[order]
        return selected,uncertainty[selected]
    if strategy not in ["diversity","hybrid"]: raise ValueError(strategy)
    # Farthest-first relative to labelled set AND earlier picks in this batch.
    novelty=1-sim[np.ix_(candidates,labelled)].max(axis=1)
    remaining=np.arange(len(candidates)); selected=[]; scores=[]
    for _ in range(k):
        if strategy=="diversity": scores_now=novelty[remaining]
        else: scores_now=weight*ranks(uncertainty[candidates[remaining]])+(1-weight)*ranks(novelty[remaining])
        j=int(np.argmax(scores_now)); pos=remaining[j]; pick=candidates[pos]
        selected.append(pick); scores.append(float(scores_now[j]))
        novelty=np.minimum(novelty,1-sim[candidates,pick])
        remaining=np.delete(remaining,j)
    return np.asarray(selected),np.asarray(scores)

class Oracle:
    """Counts acquired experimental labels; no acquisitions outside the pool."""
    def __init__(self, y):
        self._y=np.asarray(y); self.seen=set()
        assert np.isfinite(self._y).all()
    def reveal(self, ids):
        ids=np.asarray(ids,dtype=int)
        if len(set(ids))!=len(ids) or set(ids)&self.seen or np.any(ids<0) or np.any(ids>=len(self._y)):
            raise ValueError("Invalid or repeated acquisition")
        self.seen.update(map(int,ids))
        return self._y[ids].copy()

def fit_forest(x,y,seed,cfg):
    # Training-only median imputation; all-missing columns use 0 consistently.
    med=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0. for col in x.T],dtype=np.float32)
    clean=lambda a: np.where(np.isfinite(a),a,med).astype(np.float32)
    model=RandomForestRegressor(n_estimators=cfg["n_trees"],max_features="sqrt",
            min_samples_leaf=2,random_state=seed,n_jobs=cfg["n_jobs"],bootstrap=True)
    model.fit(clean(x),y)
    return model,clean

def evaluate(y,p):
    return dict(MAE=float(mean_absolute_error(y,p)),RMSE=float(np.sqrt(mean_squared_error(y,p))),
                R2=float(r2_score(y,p)),Spearman=float(spearmanr(y,p).statistic) if np.std(p)>0 and np.std(y)>0 else np.nan)

def campaign(x,y,xt,yt,sim,initial,seed,strategy,cfg):
    """Return metrics, acquisition records and final predictions for one campaign."""
    rng=np.random.default_rng(seed+9000)
    oracle=Oracle(y); labelled=list(map(int,initial)); observed=list(oracle.reveal(initial))
    acquired=[dict(round=0,index=i,score=np.nan) for i in labelled]; curve=[]; round_no=0
    while True:
        t=time.perf_counter()
        model,clean=fit_forest(x[labelled],np.asarray(observed),seed+1009*round_no,cfg)
        pred=model.predict(clean(xt))
        mean_pred=np.full(len(yt),np.median(observed))
        curve.append(dict(round=round_no,n_labels=len(labelled),**evaluate(yt,pred),
                          median_baseline_MAE=float(mean_absolute_error(yt,mean_pred)),
                          seconds=time.perf_counter()-t))
        if len(labelled)==cfg["budget"]: break
        candidates=np.setdiff1d(np.arange(len(x)),labelled)
        k=min(cfg["batch"],cfg["budget"]-len(labelled))
        uncertainty=np.zeros(len(x))
        if strategy in ["uncertainty","hybrid"]:
            cx=clean(x[candidates])
            # Tree spread is a heuristic for disagreement, not a calibrated interval.
            uncertainty[candidates]=np.std(np.stack([tree.predict(cx) for tree in model.estimators_]),axis=0)
        selected,scores=choose_batch(strategy,candidates,labelled,uncertainty,sim,k,rng,cfg["hybrid_uncertainty_weight"])
        new=oracle.reveal(selected); labelled.extend(map(int,selected)); observed.extend(new.tolist())
        round_no+=1
        acquired.extend(dict(round=round_no,index=int(i),score=float(sc)) for i,sc in zip(selected,scores))
        assert len(labelled)==len(set(labelled))==len(oracle.seen)
    assert len(labelled)==cfg["budget"]
    return pd.DataFrame(curve),pd.DataFrame(acquired),pred

def summarize(curves):
    rows=[]
    for (e,seed,st),g in curves.groupby(["endpoint","seed","strategy"]):
        g=g.sort_values("n_labels"); b=g.n_labels.to_numpy(); err=g.MAE.to_numpy()
        area=float(np.sum(np.diff(b)*(err[1:]+err[:-1])/2)/(b[-1]-b[0]))
        rows.append(dict(endpoint=e,seed=seed,strategy=st,normalized_AULC_MAE=area,
                         final_MAE=err[-1],final_R2=g.R2.iloc[-1]))
    sm=pd.DataFrame(rows)
    baseline=sm[sm.strategy=="random"][["endpoint","seed","normalized_AULC_MAE","final_MAE"]].rename(columns={"normalized_AULC_MAE":"random_AULC","final_MAE":"random_final_MAE"})
    sm=sm.merge(baseline,on=["endpoint","seed"],validate="many_to_one")
    sm["AULC_improvement_pct"]=100*(sm.random_AULC-sm.normalized_AULC_MAE)/sm.random_AULC.replace(0,np.nan)
    sm["final_MAE_improvement_pct"]=100*(sm.random_final_MAE-sm.final_MAE)/sm.random_final_MAE.replace(0,np.nan)
    # Retrospective label-efficiency: first observed budget achieving random's final MAE
    # for the matched seed. Not used to choose a model or stop training.
    efficiencies=[]
    for _,r in sm.iterrows():
        g=curves[(curves.endpoint==r.endpoint)&(curves.seed==r.seed)&(curves.strategy==r.strategy)]
        hit=g[g.MAE<=r.random_final_MAE+1e-12].n_labels
        efficiencies.append(float(hit.min()) if len(hit) else np.nan)
    sm["first_budget_at_random_final_MAE"]=efficiencies
    sm["labels_saved_vs_random_budget"]=curves.n_labels.max()-sm.first_budget_at_random_final_MAE
    return sm

def plots(curves,sm,figdir):
    colors=dict(random="#6b7280",uncertainty="#bd711c",diversity="#376da4",hybrid="#177d68")
    for j,e in enumerate(curves.endpoint.unique()):
        g=curves[curves.endpoint==e]
        stem=f"{j+1:02d}"
        for metric in ["MAE","R2"]:
            fig,ax=plt.subplots(figsize=(7.4,4.7))
            for st in STRATEGIES:
                a=g[g.strategy==st].groupby("n_labels")[metric].agg(["mean","std"])
                x=a.index.to_numpy(); mu=a["mean"].to_numpy(); sd=a["std"].fillna(0).to_numpy()
                ax.plot(x,mu,label=st,color=colors[st],lw=2)
                ax.fill_between(x,mu-sd,mu+sd,color=colors[st],alpha=.12)
            ax.set(xlabel="Acquired experimental labels",ylabel=metric+(f" ({ENDPOINTS[e]})" if metric=="MAE" else ""),title=e+" | fixed scaffold test")
            ax.legend(frameon=False); ax.grid(alpha=.15); fig.tight_layout()
            fig.savefig(figdir/f"{stem}_{metric}_learning.png",dpi=300); plt.close(fig)
        fig,ax=plt.subplots(figsize=(7.4,4.7))
        a=sm[sm.endpoint==e]
        vals=[a[a.strategy==st].AULC_improvement_pct.to_numpy() for st in STRATEGIES]
        for i,(st,v) in enumerate(zip(STRATEGIES,vals)):
            ax.scatter(np.full(len(v),i)+np.linspace(-.10,.10,len(v)),v,color=colors[st],s=32)
            ax.plot([i-.2,i+.2],[np.mean(v)]*2,color="black",lw=2)
        ax.axhline(0,color="gray",lw=1); ax.set_xticks(range(4),STRATEGIES)
        ax.set(ylabel="Integrated MAE reduction vs matched random (%)",title=e+" | paired seed comparisons")
        fig.tight_layout(); fig.savefig(figdir/f"{stem}_efficiency.png",dpi=300);plt.close(fig)

def run(out="ActiveADMET_outputs",cfg=None,endpoints=None):
    cfg=dict(CONFIG if cfg is None else cfg); endpoints=list(ENDPOINTS if endpoints is None else endpoints)
    out=Path(out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f"Use a new empty output directory: {out}")
    out.mkdir(exist_ok=True,parents=True); res=out/"results"; figs=out/"figures"
    res.mkdir(exist_ok=True); figs.mkdir(exist_ok=True)
    dump({"status":"RUNNING","config":cfg,"dataset_revision":REVISION,"endpoints":endpoints},out/"run_status.json")
    raw=load_public(); df,x,fps,audit=curate(raw); dump(audit,res/"data_audit.json")
    print("Dataset audit:",audit,flush=True)
    tr,te=fixed_split(df,cfg["split_seed"])
    assignment=df[["id","smiles","scaffold"]].copy(); assignment["partition"]="pool"; assignment.loc[te,"partition"]="test"
    for e in ENDPOINTS: assignment[e+"_available"]=df[e].notna()
    assignment.to_csv(res/"split_assignments.csv.gz",index=False,compression="gzip")
    tables=[]; acquisitions=[]; predictions=[]; splits=[]
    for e in endpoints:
        y=df[e].to_numpy(); pool=tr[np.isfinite(y[tr])]; test=te[np.isfinite(y[te])]
        assert len(pool)>=cfg["budget"] and len(test)>=30,(e,len(pool),len(test))
        assert not set(df.scaffold.iloc[pool])&set(df.scaffold.iloc[test])
        splits.append(dict(endpoint=e,pool_labels=len(pool),test_labels=len(test),pool_scaffolds=df.scaffold.iloc[pool].nunique(),test_scaffolds=df.scaffold.iloc[test].nunique(),shared_scaffolds=0))
        print(e,"pool",len(pool),"test",len(test),flush=True)
        sim=similarity_matrix([fps[i] for i in pool])
        for seed in cfg["seeds"]:
            initial=np.random.default_rng(seed).choice(len(pool),cfg["initial"],replace=False)
            init_metrics=[]
            for st in STRATEGIES:
                curve,acq,pred=campaign(x[pool],y[pool],x[test],y[test],sim,initial,seed,st,cfg)
                init_metrics.append(curve.MAE.iloc[0])
                curve=curve.assign(endpoint=e,seed=seed,strategy=st); tables.append(curve)
                acq["molecule_id"]=df.id.iloc[pool[acq["index"].to_numpy()]].to_numpy()
                acquisitions.append(acq.drop(columns="index").assign(endpoint=e,seed=seed,strategy=st))
                predictions.append(pd.DataFrame(dict(endpoint=e,seed=seed,strategy=st,molecule_id=df.id.iloc[test].to_numpy(),observed=y[test],predicted=pred)))
                print(f"  seed={seed} {st}: final MAE={curve.MAE.iloc[-1]:.4g}",flush=True)
            assert np.allclose(init_metrics,init_metrics[0],rtol=1e-9,atol=1e-10),"Unequal initial comparisons"
        del sim
        pd.concat(tables,ignore_index=True).to_csv(res/"learning_curves.csv",index=False)
    curves=pd.concat(tables,ignore_index=True); acq=pd.concat(acquisitions,ignore_index=True)
    pred=pd.concat(predictions,ignore_index=True); split_df=pd.DataFrame(splits)
    assert not set(acq.molecule_id)&set(assignment.loc[assignment.partition=="test","id"])
    for _,g in acq.groupby(["endpoint","seed","strategy"]): assert len(g)==g.molecule_id.nunique()==cfg["budget"]
    for _,g in acq[acq["round"]==0].groupby(["endpoint","seed"]):
        sets=[set(h.molecule_id) for _,h in g.groupby("strategy")]; assert all(s==sets[0] for s in sets)
    expected_rounds=1+int(np.ceil((cfg["budget"]-cfg["initial"])/cfg["batch"]))
    assert len(curves)==len(endpoints)*len(cfg["seeds"])*len(STRATEGIES)*expected_rounds
    sm=summarize(curves); stats=sm.groupby(["endpoint","strategy"]).agg(
        mean_AULC=("normalized_AULC_MAE","mean"),SD_AULC=("normalized_AULC_MAE","std"),
        mean_final_MAE=("final_MAE","mean"),SD_final_MAE=("final_MAE","std"),
        mean_AULC_improvement_pct=("AULC_improvement_pct","mean"),
        seeds_reaching_random_final_MAE=("first_budget_at_random_final_MAE","count")).reset_index()
    split_df.to_csv(res/"endpoint_split_counts.csv",index=False)
    acq.to_csv(res/"acquisitions.csv.gz",index=False,compression="gzip")
    pred.to_csv(res/"final_predictions.csv.gz",index=False,compression="gzip")
    sm.to_csv(res/"paired_efficiency.csv",index=False); stats.to_csv(res/"summary.csv",index=False)
    curves.groupby(["endpoint","strategy","n_labels"])[["MAE","RMSE","R2","Spearman"]].agg(["mean","std","count"]).to_csv(res/"curve_summary.csv")
    plots(curves,sm,figs)
    dump({"dataset":REPO,"revision":REVISION,"license":"CC BY 4.0","python":platform.python_version(),
          "packages":{p:version(p) for p in ["rdkit","numpy","pandas","scikit-learn","scipy","matplotlib","datasets"]},
          "config":cfg,"endpoints":endpoints,"model_fits":len(curves),
          "checks":["No scaffold/structure overlap","No test acquisitions","Unique acquired labels","Paired initial sets","Equal budgets","Expected round count"]},res/"provenance.json")
    lines=["# ActiveADMET | Executed run","","Retrospective simulated acquisition of previously measured labels.",
           "Negative improvement means worse than random; no prospective claim.","",
           "|Endpoint|Strategy|Mean integrated MAE|Mean final MAE|Mean integrated MAE improvement (%)|",
           "|---|---|---:|---:|---:|"]
    for r in stats.itertuples(): lines.append(f"|{r.endpoint}|{r.strategy}|{r.mean_AULC:.4g}|{r.mean_final_MAE:.4g}|{r.mean_AULC_improvement_pct:.2f}|")
    (out/"RUN_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    dump({"status":"COMPLETE","model_fits":len(curves),"endpoints":endpoints,"config":cfg},out/"run_status.json")
    manifest={str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name!="sha256.json"}
    dump(manifest,out/"sha256.json")
    print("COMPLETE",len(curves),"model fits"); return stats

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--out",default="ActiveADMET_outputs"); p.add_argument("--quick",action="store_true")
    a=p.parse_args(); c=dict(CONFIG)
    if a.quick: c.update(initial=50,batch=25,budget=100,seeds=[17],n_trees=16)
    print(run(a.out,c,["LogD"] if a.quick else None).to_string(index=False))
