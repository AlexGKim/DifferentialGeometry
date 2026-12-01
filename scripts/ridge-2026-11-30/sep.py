import sys, numpy as np
import os
S = os.environ.get("S", os.getcwd())   # cache dir; path-only change from the run copy
run = sys.argv[1]
X = np.load(f"{S}/x_{run}.npy")               # (4, ndraw, npar)
cols = open(f"{S}/cols_{run}.txt").read().split("\n")
drop = {'lp__','accept_stat__','stepsize__','treedepth__','n_leapfrog__','divergent__','energy__'}
m  = X.mean(1)                                 # (4, npar)
sd = X.std(1, ddof=1)
w  = np.sqrt((sd**2).mean(0))                  # pooled within sd
lo = np.percentile(X, 2.5, axis=1); hi = np.percentile(X, 97.5, axis=1)
rows=[]
for j,c in enumerate(cols):
    if c in drop and c!='lp__': continue
    if w[j] <= 0 or not np.isfinite(w[j]): continue
    # max pairwise mean separation in pooled within-sd
    dmax=0.0; disj=0; pair=None
    for a in range(4):
        for b in range(a+1,4):
            s = abs(m[a,j]-m[b,j])/w[j]
            if s>dmax: dmax=s; pair=(a,b)
            if hi[a,j] < lo[b,j] or hi[b,j] < lo[a,j]: disj+=1
    bw = m[:,j].std(ddof=1)/w[j]
    rows.append((dmax, disj, bw, c, j, pair))
rows.sort(reverse=True)
print(f"{run}: {len(rows)} coords, post-warmup {X.shape[1]} draws x 4 chains")
print(f"{'coord':>14} {'sep/sd':>7} {'disj':>4} {'b/w':>6}   chain means                                   within-sd")
for dmax,disj,bw,c,j,pair in rows[:30]:
    print(f"{c:>14} {dmax:7.2f} {disj:4d} {bw:6.2f}   " +
          " ".join(f"{m[k,j]:+10.4g}" for k in range(4)) + f"   {w[j]:.4g}")
print()
print("coords with any disjoint 95% pair:", sum(1 for r in rows if r[1]>0))
for dmax,disj,bw,c,j,pair in rows:
    if disj>0: print(f"   {c:>14} disj {disj}/6 sep {dmax:.2f}")
