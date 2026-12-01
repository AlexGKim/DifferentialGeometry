import os, sys, numpy as np, pandas as pd
S = os.environ.get("S", os.getcwd())
run = sys.argv[1]
base = f"runs/{run}/hier_rot-%d.csv"
hdr = None
chains = []
for i in (1,2,3,4):
    f = base % i
    with open(f) as fh:
        for line in fh:
            if not line.startswith('#'):
                hdr = line.strip().split(','); break
    keep = [c for c in hdr if not (c.startswith('s_epoch.') or c.startswith('resid_z.'))]
    df = pd.read_csv(f, comment='#', usecols=keep)
    chains.append(df)
    print(f"chain {i}: {df.shape}", flush=True)
cols = chains[0].columns
n = min(len(d) for d in chains)
post = [d.iloc[n//2:n].reset_index(drop=True) for d in chains]   # post-warmup half
X = np.stack([d[cols].to_numpy(dtype=float) for d in post])      # (4, ndraw, npar)
print("post-warmup shape", X.shape, flush=True)
np.save(f"{S}/x_{run}.npy", X)
with open(f"{S}/cols_{run}.txt","w") as fh: fh.write("\n".join(cols))
