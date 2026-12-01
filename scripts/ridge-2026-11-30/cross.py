import numpy as np, pandas as pd
for run,col in (("kc8-k812-n60","x_psi.14"),("qbar-gfix-k812-n60","x_psi.14")):
    base=f"runs/{run}/hier_rot-%d.csv"
    X=np.stack([pd.read_csv(base%i, comment='#', usecols=[col])[col].to_numpy(float)[500:1000] for i in (1,2,3,4)])
    mid=np.median(X)
    print(f"\n{run}  {col}   pooled median {mid:+.3f}  pooled range {X.min():+.2f} .. {X.max():+.2f}")
    for ch in range(4):
        s=np.sign(X[ch]-mid); nc=int((np.diff(s)!=0).sum())
        frac=float((X[ch]>mid).mean())
        print(f"   chain {ch+1}: mean {X[ch].mean():+7.3f} sd {X[ch].std(ddof=1):6.3f}  above-median frac {frac:5.3f}  midpoint crossings {nc}")
