import numpy as np, os
S=os.environ["S"]
X=np.load(f"{S}/x_kc8-k812-n60.npy"); cols=open(f"{S}/cols_kc8-k812-n60.txt").read().split("\n")
Y=X.reshape(-1,X.shape[2]); j=lambda c: cols.index(c)
gl=[j(f"{p}.{i}") for p,n in (("z_a",7),("b_til",7)) for i in range(1,n+1)]
def freeblk(pre,n):
    V=Y[:,[j(f"{pre}.{i}") for i in range(1,n+1)]]
    Q,_=np.linalg.qr(np.ones((n,1))); P=np.eye(n)-Q@Q.T
    w,U=np.linalg.eigh(P); return V@U[:,w>0.5]
A=Y[:,gl]-Y[:,gl].mean(0)
blocks={p:freeblk(p,60) for p in ("d_dev","x_s","x_p_dev")}
U=np.column_stack([b-b.mean(0) for b in blocks.values()])
def diagcond(M):                       # what a DIAGONAL metric leaves behind
    C=np.cov(M.T); d=np.sqrt(np.diag(C)); R=C/np.outer(d,d)
    w=np.linalg.eigvalsh(R); return w[-1]/w[0], np.sqrt(w[-1]/w[0])
def fullcond(M):
    w=np.linalg.eigvalsh(np.cov(M.T)); return w[-1]/w[0]
Z=np.column_stack([A,U])
c0,s0=diagcond(Z)
print(f"joint space: {Z.shape[1]} coordinates, {Z.shape[0]} draws   (metric = diag_e, confirmed in the log)")
print(f"  after a PERFECT diagonal metric: condition {c0:,.1f}   leapfrog steps ~ sqrt = {s0:,.1f}")
print(f"  after FULL whitening (dense_e):  condition {1.0:,.1f}   steps ~ 1")
# the shear: regress the coefficient block on the leading cross directions and keep the residual
def shear(k):
    Qa,Ra=np.linalg.qr(A); Qb,Rb=np.linalg.qr(U)
    Uu,s,Vt=np.linalg.svd(Qa.T@Qb)
    Wb=np.linalg.solve(Rb,Vt[:k].T)            # k per-object canonical directions
    P=U@Wb                                      # the k scalar projections
    B=np.linalg.lstsq(np.column_stack([np.ones(len(P)),P]),A,rcond=None)[0]
    Ares=A-np.column_stack([np.ones(len(P)),P])@B
    return np.column_stack([Ares,U]), s[:k]
for k in (1,2,3,6):
    Zs,s=shear(k); c,st=diagcond(Zs)
    print(f"  shear on {k} cross direction(s) (rho {', '.join(f'{v:.3f}' for v in s)}):"
          f"  condition {c:,.1f}  steps ~ {st:,.1f}   gain x{s0/st:,.2f} in steps")
print("\nsanity: the shear must leave the posterior alone.")
print(f"  det of the (w_coef, u) -> (raw, u) map is 1 by construction (unit triangular)")
print(f"  full-covariance condition, unsheared {fullcond(Z):,.1f}  vs sheared k=6 {fullcond(shear(6)[0]):,.1f}"
      "   <- invariant quantity, must be ~equal")
