"""Pool-draw robustness (paper, Ablations, "Pool draws"): five pool draws for the global and
class-temporal protocols, random forest, B = 10 and 20. Draw 0 is the main run
(results/full_study, probcover_rerun, claire_run); draws 1-4 are results/pool_draws
(configs/pool_draws.yaml). Prints per-setting means, the A/A seed-noise check
(margin = dedup-random at B = 10), and Wilcoxon + BH verdict stability across draws.

    python scripts/10_pool_draws.py
"""
import json, collections, statistics as st, os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = collections.defaultdict(dict)   # (ds, split, draw, B, strat) -> {seed: auc}
def load(f, draw_from_variant):
    for l in open(f):
        r = json.loads(l)
        if r.get("task") != "binary" or r["learner"] != "rf" or r["budget"] not in (10, 20) or r.get("roc_auc") is None: continue
        v = r["variant"]
        if draw_from_variant:
            if "_pool" not in v: continue
            split, k = v.split("_pool"); draw = int(k)
        else:
            if v not in ("full", "classtemporal"): continue
            split, draw = v, 0
        R[(r["dataset"], split, draw, r["budget"], r["strategy"])][r["seed"]] = r["roc_auc"]
for f in ["results/full_study/runs.jsonl", "results/probcover_rerun/runs.jsonl", "results/claire_run/runs.jsonl"]:
    load(f, False)
load("results/pool_draws/runs.jsonl", True)
STRATS = ["dedup_random", "margin", "typiclust", "kmeans_centroids", "kcenter", "probcover", "claire"]
DS = ["nf_ton_iot_v3", "nf_unsw_nb15_v3", "nf_bot_iot_v3", "nf_cse_cic_ids2018_v3"]
S = {"nf_ton_iot_v3": "ToN", "nf_unsw_nb15_v3": "UNSW", "nf_bot_iot_v3": "BoT", "nf_cse_cic_ids2018_v3": "CIC"}
mean = lambda d: st.mean(d.values()) if d else None
out = {}
aa = []; gain_ranges = []; rand_ranges = []; best_same = 0; nset = 0; sign_flip = []
for ds in DS:
  for split in ("full", "classtemporal"):
    for B in (10, 20):
      nset += 1
      M = {s: [mean(R.get((ds, split, d, B, s), {})) for d in range(5)] for s in STRATS}
      n = {s: [len(R.get((ds, split, d, B, s), {})) for d in range(5)] for s in STRATS}
      base = M["dedup_random"]
      print(f"\n{S[ds]} {split} B={B}  seeds/draw dedup={n['dedup_random']}")
      print(f"  {'strategy':17s} " + " ".join(f"d{d}    " for d in range(5)) + " gain-range  gain-mean")
      bests = []
      for d in range(5):
        cand = {s: M[s][d] for s in STRATS if s not in ("dedup_random", "margin") and M[s][d] is not None}
        bests.append(max(cand, key=cand.get) if cand else None)
      for s in STRATS:
        row = " ".join(f"{x:.3f}" if x is not None else "  -  " for x in M[s])
        if s != "dedup_random" and all(x is not None for x in M[s]) and all(b is not None for b in base):
          g = [a - b for a, b in zip(M[s], base)]
          extra = f"  {max(g)-min(g):.3f}     {st.mean(g):+.3f} [{min(g):+.3f},{max(g):+.3f}]"
          if s != "margin":
            gain_ranges.append((max(g) - min(g), S[ds], split, B, s))
            if min(g) < 0 < max(g): sign_flip.append((S[ds], split, B, s, round(min(g),3), round(max(g),3)))
        else: extra = ""
        print(f"  {s:17s} {row}{extra}")
      if all(b is not None for b in base): rand_ranges.append((max(base) - min(base), S[ds], split, B))
      if B == 10:
        for d in range(5):
          if M["margin"][d] is not None and base[d] is not None: aa.append((abs(M["margin"][d] - base[d]), S[ds], split, d))
      print("  best non-random per draw:", bests)
      if len(set(bests)) == 1: best_same += 1
print("\n==== SUMMARY")
print("A/A |margin-dedup| at B=10 over", len(aa), "cells: mean %.3f median %.3f max %.3f" % (st.mean(x[0] for x in aa), st.median(x[0] for x in aa), max(aa)[0]), max(aa))
print("draw-0 only A/A:", sorted([round(x[0],3) for x in aa if x[3]==0]))
print("random mean range across draws: median %.3f max %.3f" % (st.median(x[0] for x in rand_ranges), max(rand_ranges)[0]), max(rand_ranges))
gr = sorted(gain_ranges, reverse=True)
print("gain (vs dedup) range across 5 draws, %d strategy-settings: median %.3f, 75%% %.3f, max %.3f" % (len(gr), st.median(x[0] for x in gr), gr[len(gr)//4][0], gr[0][0]))
print("top 8 ranges:", [(round(x[0],3),)+x[1:] for x in gr[:8]])
print("best strategy identical in all 5 draws: %d of %d settings" % (best_same, nset))
print("gain sign flips across draws:", len(sign_flip)); [print("  ", x) for x in sign_flip]

print("\n==== VERDICT STABILITY (Wilcoxon vs dedup_random, BH per dataset x split family, per draw)")
import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
V = {}  # (ds,split,B,s,d) -> verdict
for d in range(5):
  for ds in DS:
    for split in ("full", "classtemporal"):
      keys, ps, signs = [], [], []
      for B in (10, 20):
        b = R[(ds, split, d, B, "dedup_random")]
        for s in STRATS[1:]:
          v = R.get((ds, split, d, B, s), {})
          sd = sorted(set(v) & set(b))
          x = np.array([v[i] for i in sd]); y = np.array([b[i] for i in sd])
          if len(sd) < 20 or np.allclose(x, y): p = 1.0
          else: p = wilcoxon(x, y).pvalue
          keys.append((ds, split, B, s)); ps.append(p); signs.append(np.sign(x.mean() - y.mean()))
      q = multipletests(ps, method="fdr_bh")[1]
      for k, qq, sg in zip(keys, q, signs):
        V[k + (d,)] = "+" if (qq < .05 and sg > 0) else ("-" if (qq < .05 and sg < 0) else "0")
cells = sorted({k[:4] for k in V})
stable = sum(1 for c in cells if len({V[c + (d,)] for d in range(5)}) == 1)
agree0 = sum(1 for c in cells for d in range(1, 5) if V[c + (d,)] == V[c + (0,)])
opp = [(S[c[0]],) + c[1:] + ("".join(V[c + (d,)] for d in range(5)),) for c in cells if {"+", "-"} <= {V[c + (d,)] for d in range(5)}]
print(f"strategy-settings (excl. dedup itself): {len(cells)}; same verdict in all 5 draws: {stable}")
print(f"extra-draw verdicts agreeing with draw 0: {agree0} of {4*len(cells)} ({100*agree0/(4*len(cells)):.0f}%)")
print("significant in OPPOSITE directions across draws:", opp)
nonmargin = [c for c in cells if c[3] != "margin"]
sig0 = [c for c in nonmargin if V[c + (0,)] != "0"]
held = [c for c in sig0 if all(V[c + (d,)] == V[c + (0,)] for d in range(1, 5))]
print(f"draw-0 significant (non-margin): {len(sig0)}; same sign & significant in all 4 extra draws: {len(held)}")
print("draw-0 significant but not in every extra draw:")
for c in sig0:
  if c not in held: print("  ", S[c[0]], c[1:], "".join(V[c + (d,)] for d in range(5)))
print("margin verdicts (A/A, should be 0):", "".join(V[c + (d,)] for c in cells if c[3] == "margin" for d in range(5)).count("0"), "of", 5 * len([c for c in cells if c[3] == "margin"]), "are non-significant")

print("\n==== extras")
for c in [("nf_ton_iot_v3","full",10,s) for s in ("kcenter","probcover","claire","typiclust","kmeans_centroids")]:
    print(S[c[0]], c[1:], "".join(V[c+(d,)] for d in range(5)))
G = {}
for c in nonmargin:
    ds, split, B, s = c
    G[c] = [mean(R[(ds,split,d,B,s)]) - mean(R[(ds,split,d,B,"dedup_random")]) for d in range(5)]
for thr in (0.05, 0.10):
    big = [c for c in nonmargin if abs(G[c][0]) >= thr]
    same = [c for c in big if all(np.sign(g) == np.sign(G[c][0]) for g in G[c])]
    print(f"draw-0 |gain|>={thr}: {len(big)}, same sign in all 5 draws: {len(same)}; exceptions:",
          [(S[c[0]],)+c[1:]+(tuple(round(g,3) for g in G[c]),) for c in big if c not in same])
# absolute spread of each selector's own mean across draws, vs random's
sp_sel = [max(mean(R[(c[0],c[1],d,c[2],c[3])]) for d in range(5)) - min(mean(R[(c[0],c[1],d,c[2],c[3])]) for d in range(5)) for c in nonmargin]
print("selector own-mean range across draws: median %.3f, max %.3f; random's: median %.3f max %.3f" % (st.median(sp_sel), max(sp_sel), st.median(x[0] for x in rand_ranges), max(rand_ranges)[0]))
# best-in-setting per draw, ignoring ties within 0.01? report the paper's recommended k-means centroids risk: worst gain per draw
km = [g for c in nonmargin if c[3]=="kmeans_centroids" for g in G[c]]
print("kmeans_centroids gain over all 80 draw-cells: min %.3f, share<0 %.2f, share<-0.02 %.2f" % (min(km), np.mean(np.array(km)<0), np.mean(np.array(km)<-0.02)))
for s in ("typiclust","kcenter","probcover","claire"):
    gg=[g for c in nonmargin if c[3]==s for g in G[c]]
    print(f"{s}: min {min(gg):.3f}, share<-0.02 {np.mean(np.array(gg)<-0.02):.2f}, mean {np.mean(gg):+.3f}")
m10=[V[c+(d,)] for c in cells if c[3]=="margin" and c[2]==10 for d in range(5)]
print("margin B=10 per-draw verdicts:", len(m10), "nonsig", m10.count("0"), "sig", [ (S[c[0]],c[1],d,V[c+(d,)]) for c in cells if c[3]=="margin" and c[2]==10 for d in range(5) if V[c+(d,)]!="0"])
print("margin B=20 sig:", [(S[c[0]],c[1],d,V[c+(d,)]) for c in cells if c[3]=="margin" and c[2]==20 for d in range(5) if V[c+(d,)]!="0"])
