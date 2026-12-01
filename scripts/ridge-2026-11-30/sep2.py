import sys, numpy as np, pandas as pd
run = "kc8-k812-n60"
base = f"runs/{run}/hier_rot-%d.csv"
with open(base % 1) as fh:
    for line in fh:
        if not line.startswith('#'): hdr = line.strip().split(','); break
keep = [c for c in hdr if c.startswith('s_epoch.') or c.startswith('flip_') or c in ('lp__',)]
Xs=[]
for i in (1,2,3,4):
    df = pd.read_csv(base % i, comment='#', usecols=keep)[keep]
    Xs.append(df.to_numpy(dtype=float))
X = np.stack([x[500:1000] for x in Xs])
m = X.mean(1); sd = X.std(1, ddof=1); w = np.sqrt((sd**2).mean(0))
lo = np.percentile(X,2.5,axis=1); hi = np.percentile(X,97.5,axis=1)
best=[]
for j,c in enumerate(keep):
    if w[j] <= 0:
        rng = X[:,:,j].max()-X[:,:,j].min()
        if c.startswith('flip'): print(f"  {c}: constant, value {X[0,0,j]:g}, range over all chains {rng:g}")
        continue
    d=0.0; disj=0
    for a in range(4):
        for b in range(a+1,4):
            d=max(d,abs(m[a,j]-m[b,j])/w[j])
            if hi[a,j]<lo[b,j] or hi[b,j]<lo[a,j]: disj+=1
    best.append((d,disj,c,j))
best.sort(reverse=True)
print(f"\ns_epoch/flip block: {len(best)} varying coords")
print(f"{'coord':>14} {'sep/sd':>7} {'disj':>4}   chain means")
for d,disj,c,j in best[:10]:
    print(f"{c:>14} {d:7.2f} {disj:4d}   " + " ".join(f"{m[k,j]:+10.4g}" for k in range(4)))
print("disjoint coords:", sum(1 for b in best if b[1]>0))
# flips, all chains, all draws
fl = [c for c in keep if c.startswith('flip')]
if fl:
    idx=[keep.index(c) for c in fl]
    Xa = np.stack(Xs)[:,:,idx]
    print("\nflip columns:", len(fl))
    for k,c in enumerate(fl[:4]):
        vals=[np.unique(Xa[ch,:,k]) for ch in range(4)]
        print(f"  {c}: " + " | ".join(np.array2string(v, precision=3, threshold=6) for v in vals))
    uniq = np.unique(Xa)
    print("  all flip values seen:", uniq[:10], "n_unique", uniq.size)
