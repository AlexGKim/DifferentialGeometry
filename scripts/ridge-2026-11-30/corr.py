import numpy as np, pandas as pd, os
from scipy.stats import norm, rankdata, spearmanr
S=os.environ["S"]
Q=pd.read_csv(f"{S}/qual.csv").set_index("idx")

def ranknorm(Y):
    C,N,P=Y.shape; flat=Y.reshape(C*N,P); out=np.empty_like(Y)
    for j in range(P):
        col=flat[:,j]
        if np.allclose(col,col[0]): out[...,j]=0.0; continue
        out[...,j]=norm.ppf((rankdata(col)-3/8)/(C*N+1/4)).reshape(C,N)
    return out
def split_rhat(Y):
    h=Y.shape[1]//2; Z=np.concatenate([Y[:,:h],Y[:,h:2*h]],axis=0)
    m,n=Z.shape[0],Z.shape[1]; cm=Z.mean(1); cv=Z.var(1,ddof=1)
    W=cv.mean(0); B=cm.var(0,ddof=1)*n
    with np.errstate(divide='ignore',invalid='ignore'): r=np.sqrt(((n-1)*W+B)/n/W)
    return r
def ess(Y):   # bulk ESS, rank-normalised, Vehtari et al. autocovariance
    Z=ranknorm(Y); C,N,P=Z.shape; out=np.empty(P)
    for j in range(P):
        x=Z[:,:,j]; W=x.var(1,ddof=1).mean(); cm=x.mean(1)
        var=((N-1)*W+cm.var(ddof=1)*N)/N
        acov=np.zeros((C,N))
        for ch in range(C):
            y=x[ch]-x[ch].mean(); f=np.fft.rfft(y,2*N); acov[ch]=np.fft.irfft(f*np.conj(f))[:N]/N
        rho=1-(W-acov.mean(0))/var
        t,k=1.0,1
        while k+1<N:
            p=rho[k]+rho[k+1]
            if p<0: break
            t+=2*p; k+=2
        out[j]=C*N/t
    return out

res={}
for run in ("kc8-k812-n60","qbar-gfix-k812-n60"):
    base=f"runs/{run}/hier_rot-%d.csv"
    cols=[f"x_psi.{i}" for i in range(1,61)]
    X=np.stack([pd.read_csv(base%i, comment='#', usecols=cols)[cols].to_numpy(float)[500:1000] for i in (1,2,3,4)])
    r=split_rhat(ranknorm(X))
    m=X.mean(1); sd=np.sqrt((X.std(1,ddof=1)**2).mean(0))
    sep=np.array([max(abs(m[a,j]-m[b,j]) for a in range(4) for b in range(a+1,4))/sd[j] for j in range(60)])
    res[run]=pd.DataFrame(dict(rhat=r, sep=sep, ess=ess(X), mean=X.reshape(-1,60).mean(0),
                               sd=sd, absmean=np.abs(X.reshape(-1,60).mean(0))),
                          index=pd.Index(range(1,61),name="idx"))
    print(f"\n{run}: x_psi R-hat  median {np.median(r):.4f}  max {r.max():.4f} (object {r.argmax()+1})")

metrics=['n','n_g','n_r','n_g_pre','n_det','n_det_g','med_snr','max_snr','snr_sum',
         'ph_min','ph_max','n_near','gap_g','gap_r','gap_near','z','mwebv','x1','c','m_bright']
for run,T in res.items():
    D=Q.join(T)
    print(f"\n=== {run}: Spearman rho of x_psi R-hat against per-object data quality (n=60)")
    out=[]
    for k in metrics:
        v=D[k].to_numpy(float); msk=np.isfinite(v)
        rho,p=spearmanr(v[msk],D.rhat.to_numpy()[msk])
        out.append((abs(rho),rho,p,k,int(msk.sum())))
    out.sort(reverse=True)
    print(f"{'metric':>10} {'rho':>7} {'p':>8}  n")
    for a,rho,p,k,nn in out: print(f"{k:>10} {rho:+7.3f} {p:8.4f}  {nn}")
    # the model's own amplitude, as a control: is it |x_psi| rather than data quality?
    for k in ('absmean','sd','ess'):
        rho,p=spearmanr(D[k],D.rhat); print(f"  control {k:>8}: rho {rho:+.3f}  p {p:.4f}")
res['kc8-k812-n60'].join(Q).to_csv(f"{S}/kc8_join.csv")
res['qbar-gfix-k812-n60'].join(Q).to_csv(f"{S}/qbar_join.csv")
