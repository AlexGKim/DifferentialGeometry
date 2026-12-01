"""The one place a genuine second basin could hide: qbar-gfix's s_epoch reaches
R-hat 4.19 and resid_z 2.58, which is not a ridge signature.  Is any per-object
quantity split DISCRETELY between chains?"""
import glob, numpy as np
def load(p, warm=500):
    names, rows = None, []
    for ln in open(p):
        if ln.startswith('#'): continue
        q = ln.rstrip('\n').split(',')
        if names is None: names = q; continue
        if len(q) != len(names): continue
        rows.append([float(x) for x in q])
    return names, np.asarray(rows)[warm:]
run='runs/qbar-gfix-k812-n60'
fs=sorted(glob.glob(f'{run}/hier_rot-*.csv'))
D=[load(f) for f in fs]; names=D[0][0]; ix={k:i for i,k in enumerate(names)}
n=min(len(d[1]) for d in D)
def srh(X):
    m,nn=X.shape; h=nn//2
    s=np.concatenate([X[:,:h],X[:,h:2*h]],0)
    w=s.var(1,ddof=1).mean(); b=h*s.mean(1).var(ddof=1)
    return np.sqrt(((h-1)/h*w+b/h)/w) if w>0 else np.nan
worst=[]
for k in names:
    if not (k.startswith('s_epoch.') or k.startswith('delta_t.') or k.startswith('x_psi.')
            or k.startswith('alpha.') or k.startswith('x_s.')): continue
    X=np.stack([d[1][:n, ix[k]] for d in D])
    if X.std()==0: continue
    worst.append((srh(X), k))
worst.sort(reverse=True)
print('qbar-gfix, worst per-object R-hat, and whether the split is discrete:')
for r,k in worst[:6]:
    X=np.stack([d[1][:n, ix[k]] for d in D])
    b=X.mean(1); w=X.std(1,ddof=1)
    lo=np.percentile(X,2.5,axis=1); hi=np.percentile(X,97.5,axis=1)
    dis=sum(1 for i in range(4) for j in range(i+1,4) if hi[i]<lo[j] or hi[j]<lo[i])
    h=n//2; drift=(X[:,h:].mean(1)-X[:,:h].mean(1))/w
    # a discrete jump would show as a bimodal pooled histogram with an empty gap
    P=X.ravel(); cnt,edges=np.histogram(P,bins=40)
    gaps=np.sum(cnt==0)
    print(f'  {k:14s} R-hat {r:6.3f}  chain means ' + ' '.join(f'{v:+9.3f}' for v in b)
          + f'  within-sd {w.mean():7.4f}')
    print(f'  {"":14s} disjoint 95% pairs {dis}/6   empty histogram bins {gaps}/40   '
          f'drift ' + ' '.join(f'{v:+5.2f}' for v in drift))
