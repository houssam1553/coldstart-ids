import json,sys,collections,numpy as np
from scipy.stats import wilcoxon,mannwhitneyu
from statsmodels.stats.multitest import multipletests
R=collections.defaultdict(dict)
for f in ["results/full_study/runs.jsonl","results/probcover_rerun/runs.jsonl"]:
    try:
        for l in open(f):
            r=json.loads(l)
            if r.get("task")!="binary" or r["strategy"]=="oneclass" or r.get("roc_auc") is None: continue
            if r["budget"] not in (10,20): continue
            R[(r["dataset"],r["variant"],r["learner"],r["budget"],r["strategy"])][r["seed"]]=r["roc_auc"]
    except FileNotFoundError: print("missing",f)
pw,pm,keys=[],[],[]
for k,v in R.items():
    if k[4] in ("dedup_random",) : continue
    b=R.get(k[:4]+("dedup_random",))
    if not b: continue
    s=sorted(set(v)&set(b))
    if len(s)<20: continue
    x=np.array([v[i] for i in s]); y=np.array([b[i] for i in s])
    if np.allclose(x,y): continue
    pw.append(wilcoxon(x,y).pvalue); pm.append(mannwhitneyu(x,y).pvalue); keys.append(k)
pw,pm=np.array(pw),np.array(pm)
qw=multipletests(pw,method="fdr_bh")[1]; qm=multipletests(pm,method="fdr_bh")[1]
agree=((qw<.05)==(qm<.05)).sum()
print("comparisons",len(pw),"agree",agree,"wilcoxon sig",(qw<.05).sum(),"MW sig",(qm<.05).sum())
print("sig only W",((qw<.05)&(qm>=.05)).sum(),"sig only MW",((qm<.05)&(qw>=.05)).sum())
fam=collections.defaultdict(list)
for i,k in enumerate(keys): fam[k[:2]].append(i)
qw2=np.empty_like(pw); qm2=np.empty_like(pm)
for f,ix in fam.items():
    qw2[ix]=multipletests(pw[ix],method="fdr_bh")[1]; qm2[ix]=multipletests(pm[ix],method="fdr_bh")[1]
print("per-family: agree",((qw2<.05)==(qm2<.05)).sum(),"of",len(pw),"W sig",(qw2<.05).sum(),"MW sig",(qm2<.05).sum())
print("datasets",sorted({k[0] for k in keys}))
