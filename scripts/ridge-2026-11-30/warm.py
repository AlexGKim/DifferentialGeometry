import numpy as np, pandas as pd
base = "runs/kc8-k812-n60/hier_rot-%d.csv"
cols = ['lp__','d.1','mu_x_psi','x_psi.14','sigma_b.1','kappa0','divergent__']
Xs=[pd.read_csv(base%i, comment='#', usecols=cols)[cols].to_numpy(float) for i in (1,2,3,4)]
X=np.stack(Xs)
print("draws per chain:", X.shape[1], "(warmup 0-499, sampling 500-999)")
for k,c in enumerate(cols[:-1]):
    print(f"\n{c}")
    for lab,sl in (("w 100-250",slice(100,250)),("w 250-450",slice(250,450)),
                   ("w 451-500",slice(451,500)),("s 500-750",slice(500,750)),("s 750-1000",slice(750,1000))):
        seg=X[:,sl,k]
        mu=seg.mean(1); w=np.sqrt((seg.std(1,ddof=1)**2).mean())
        sep=max(abs(mu[a]-mu[b]) for a in range(4) for b in range(a+1,4))/w if w>0 else np.nan
        print(f"  {lab:>10} " + " ".join(f"{v:+10.4g}" for v in mu) + f"   within-sd {w:9.4g}  max sep/sd {sep:5.2f}")
