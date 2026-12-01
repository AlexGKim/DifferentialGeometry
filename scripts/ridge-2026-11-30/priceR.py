import numpy as np, os
S=os.environ["S"]
X=np.load(f"{S}/x_kc8-k812-n60.npy"); cols=open(f"{S}/cols_kc8-k812-n60.txt").read().split("\n")
Y=X.reshape(-1,X.shape[2]); j=lambda c: cols.index(c)
coef=[j(f"z_a.{i}") for i in range(1,8)]+[j(f"b_til.{i}") for i in range(1,8)] \
    +[j(f"z_c.{i}") for i in range(1,9)]+[j(f"d_til.{i}") for i in range(1,13)]
print(f"coefficient block R spans: {len(coef)} coords (z_a 7, b_til 7, z_c 8, d_til 12)")
def freeblk(pre,n):
    V=Y[:,[j(f"{pre}.{i}") for i in range(1,n+1)]]
    Q,_=np.linalg.qr(np.ones((n,1))); P=np.eye(n)-Q@Q.T
    w,U=np.linalg.eigh(P); return V@U[:,w>0.5]
C34=Y[:,coef]-Y[:,coef].mean(0)
per=[(p,freeblk(p,60)) for p in ("d_dev","x_s","x_p_dev","x_psi_dev","c_dev")]
def dcond(M):
    c=np.cov(M.T); d=np.sqrt(np.diag(c)); r=c/np.outer(d,d); w=np.linalg.eigvalsh(r)
    return w[-1]/w[0], np.sqrt(w[-1]/w[0])
def whiten(M):
    c=np.cov(M.T); w,U=np.linalg.eigh(c); return M@U@np.diag(1/np.sqrt(np.clip(w,1e-300,None)))
print("\ncondition after a PERFECT diagonal metric, and the leapfrog steps it implies")
for lab, Z in (
    ("coefficient block alone, R = I", C34),
    ("coefficient block alone, R whitens it", whiten(C34)),
):
    c,s=dcond(Z); print(f"  {lab:<42} cond {c:12,.0f}   steps ~ {s:7.1f}")
U=np.column_stack([b-b.mean(0) for _,b in per])
for lab, Z in (
    ("joint, R = I  (what kc8 ran)", np.column_stack([C34,U])),
    ("joint, R whitens the coefficients", np.column_stack([whiten(C34),U])),
    ("joint, R whitens + every per-obj block whitened", np.column_stack([whiten(C34)]+[whiten(b) for _,b in per])),
):
    c,s=dcond(Z); print(f"  {lab:<42} cond {c:12,.0f}   steps ~ {s:7.1f}")
print("\n(the invariant check: full dense whitening of the joint space gives cond 1, steps 1,")
print(" and the posterior over derived quantities is identical in every row above)")
