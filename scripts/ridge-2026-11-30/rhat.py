import numpy as np, pandas as pd, re, sys
import os
S = os.environ.get("S", os.getcwd())   # cache dir; path-only change from the run copy
from scipy.stats import norm, rankdata
run="kc8-k812-n60"; base=f"runs/{run}/hier_rot-%d.csv"
with open(base%1) as fh:
    for line in fh:
        if not line.startswith('#'): hdr=line.strip().split(','); break
samp={'lp__','accept_stat__','stepsize__','treedepth__','n_leapfrog__','divergent__','energy__'}
keep=[c for c in hdr if c not in samp or c=='lp__']
Xs=[pd.read_csv(base%i, comment='#', usecols=keep)[keep].to_numpy(float)[500:1000] for i in (1,2,3,4)]
X=np.stack(Xs)                                   # (4, 500, P)
C,N,P=X.shape; print(f"{run}: {C} chains x {N} post-warmup draws x {P} quantities", flush=True)

def split_rhat(Y):                               # Y (C, N, P) -> (P,)
    h=Y.shape[1]//2
    Z=np.concatenate([Y[:,:h],Y[:,h:2*h]],axis=0) # 2C half-chains
    m=Z.shape[0]; n=Z.shape[1]
    cm=Z.mean(1); cv=Z.var(1,ddof=1)
    W=cv.mean(0); B=cm.var(0,ddof=1)*n
    var=((n-1)*W+B)/n
    with np.errstate(divide='ignore',invalid='ignore'):
        r=np.sqrt(var/W)
    r[~np.isfinite(r)]=np.nan
    return r
def ranknorm(Y):
    C,N,P=Y.shape; out=np.empty_like(Y)
    flat=Y.reshape(C*N,P)
    for j in range(P):
        col=flat[:,j]
        if np.allclose(col,col[0]): out[...,j]=0.0; continue
        r=rankdata(col)
        out[...,j]=norm.ppf((r-3/8)/(C*N+1/4)).reshape(C,N)
    return out
Z=ranknorm(X)
r_bulk=split_rhat(Z)
Zf=ranknorm(np.abs(X-np.median(X.reshape(C*N,P),axis=0)))
r_tail=split_rhat(Zf)
r=np.fmax(r_bulk,r_tail)
block=np.array([re.sub(r'\.\d+$','',c) for c in keep])
np.save(f"{S}/rhat.npy",np.vstack([r,r_bulk,r_tail])); open(f"{S}/rhat_cols.txt","w").write("\n".join(keep))
ok=np.isfinite(r)
print(f"finite R-hat for {ok.sum()} of {P} (constant columns excluded)")
q=[50,75,90,95,99,99.5,99.9,100]
print("quantiles of max(R-hat_bulk, R-hat_tail):")
for p in q: print(f"   {p:5.1f}%  {np.nanpercentile(r[ok],p):.4f}")
for t in (1.01,1.02,1.05,1.1,1.2,1.5):
    print(f"   > {t:<5}: {(r[ok]>t).sum():5d}  ({100*(r[ok]>t).mean():5.2f}%)")
print("\ntop 25 by max R-hat:")
o=np.argsort(-np.where(ok,r,-1))
print(f"{'quantity':>16} {'Rhat':>7} {'bulk':>7} {'tail':>7}")
for j in o[:25]:
    print(f"{keep[j]:>16} {r[j]:7.4f} {r_bulk[j]:7.4f} {r_tail[j]:7.4f}")
print("\nby block (finite only): n, median, max, count>1.05")
rows=[]
for b in sorted(set(block[ok])):
    s=r[(block==b)&ok]
    if s.size: rows.append((np.nanmax(s), b, s.size, np.nanmedian(s), (s>1.05).sum()))
rows.sort(reverse=True)
print(f"{'block':>16} {'n':>5} {'median':>7} {'max':>7} {'>1.05':>6}")
for mx,b,n_,md,c05 in rows[:22]:
    print(f"{b:>16} {n_:5d} {md:7.4f} {mx:7.4f} {c05:6d}")
