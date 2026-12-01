import numpy as np, os
S=os.environ["S"]
X=np.load(f"{S}/x_kc8-k812-n60.npy"); cols=open(f"{S}/cols_kc8-k812-n60.txt").read().split("\n")
Y=X.reshape(-1,X.shape[2]); j=lambda c: cols.index(c)
gl=[j(f"{p}.{i}") for p,n in (("z_a",7),("b_til",7)) for i in range(1,n+1)]
def freeblk(pre,n):
    V=Y[:,[j(f"{pre}.{i}") for i in range(1,n+1)]]
    Q,_=np.linalg.qr(np.ones((n,1))); P=np.eye(n)-Q@Q.T
    w,U=np.linalg.eigh(P); return V@U[:,w>0.5]
parts=[("globals",Y[:,gl]-Y[:,gl].mean(0))]+[(p,freeblk(p,60)-freeblk(p,60).mean(0)) for p in ("d_dev","x_s","x_p_dev")]
sizes=[p[1].shape[1] for p in parts]; off=np.cumsum([0]+sizes)
Z=np.column_stack([p[1] for p in parts])
C=np.cov(Z.T); d=np.sqrt(np.diag(C)); Rm=C/np.outer(d,d)
w,V=np.linalg.eigh(Rm)
print(f"correlation matrix of the joint space, {Z.shape[1]} coords, {Z.shape[0]} draws")
print(f"  eigenvalues: max {w[-1]:.3f}  min {w[0]:.3e}   condition {w[-1]/w[0]:,.0f}")
print(f"  smallest ten: " + " ".join(f"{v:.2e}" for v in w[:10]))
def spread(v):
    return "  ".join(f"{nm} {100*np.sum(v[off[i]:off[i+1]]**2):5.1f}%" for i,(nm,_) in enumerate(parts))
print("\nwhere the extreme directions live (percent of norm^2 per block):")
for k,lab in ((0,"smallest eigval"),(1,"2nd smallest"),(2,"3rd smallest"),(-1,"largest")):
    print(f"  {lab:>15}: {spread(V[:,k])}")
print("\nhow many directions are worse than a given condition, counting from the bottom:")
for t in (1e-4,1e-3,1e-2,1e-1):
    print(f"   eigenvalue < {t:g}: {int((w<t).sum()):4d} directions  (condition contribution {w[-1]/t:,.0f})")
# block-diagonal whitening only (what a per-block rotation like R can do at best)
Wb=[]
for nm,M in parts:
    c=np.cov(M.T); ww,UU=np.linalg.eigh(c); Wb.append(M@UU@np.diag(1/np.sqrt(np.clip(ww,1e-300,None))))
Zb=np.column_stack(Wb); cb=np.cov(Zb.T); db=np.sqrt(np.diag(cb)); Rb=cb/np.outer(db,db)
wb=np.linalg.eigvalsh(Rb)
print(f"\nbest possible BLOCK-wise rotation (each block whitened internally, R's reach):")
print(f"   condition {wb[-1]/wb[0]:,.0f}   steps ~ {np.sqrt(wb[-1]/wb[0]):,.1f}")
print(f"compare: diagonal only {w[-1]/w[0]:,.0f} (steps {np.sqrt(w[-1]/w[0]):,.1f});  full dense whitening 1 (steps 1)")
