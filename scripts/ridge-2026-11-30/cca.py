import numpy as np, os
S=os.environ["S"]
X=np.load(f"{S}/x_kc8-k812-n60.npy"); cols=open(f"{S}/cols_kc8-k812-n60.txt").read().split("\n")
Y=X.reshape(-1,X.shape[2]); j=lambda c: cols.index(c)
G=[("z_a",7),("b_til",7)]
gl=[j(f"{p}.{i}") for p,n in G for i in range(1,n+1)]
gname=[f"{p}.{i}" for p,n in G for i in range(1,n+1)]
A=Y[:,gl]-Y[:,gl].mean(0)
def freeblock(pre, n):
    V=Y[:,[j(f"{pre}.{i}") for i in range(1,n+1)]]
    V=V-V.mean(0)
    # drop the exact null direction of sum_to_zero
    Q,_=np.linalg.qr(np.ones((n,1))); P=np.eye(n)-Q@Q.T
    w,U=np.linalg.eigh(P); B=U[:,w>0.5]        # n-1 orthonormal columns
    return V@B
def cca(A,B):
    Qa,Ra=np.linalg.qr(A); Qb,Rb=np.linalg.qr(B)
    s=np.linalg.svd(Qa.T@Qb, compute_uv=False); return s
for pre,n in (("d_dev",60),("x_psi_dev",60),("x_p_dev",60),("c_dev",60),("x_s",60)):
    B=freeblock(pre,n); s=cca(A,B)
    print(f"{pre:>10}: canonical correlations with the 14 global coefficients")
    print("            " + " ".join(f"{v:.3f}" for v in s))
    print(f"            above 0.9: {(s>0.9).sum()}   above 0.7: {(s>0.7).sum()}   above 0.5: {(s>0.5).sum()}")
# which globals and which d_dev directions the leading pair uses
B=freeblock("d_dev",60)
Qa,Ra=np.linalg.qr(A); Qb,Rb=np.linalg.qr(B)
U,s,Vt=np.linalg.svd(Qa.T@Qb)
wa=np.linalg.solve(Ra,U[:,0]); wa/=np.linalg.norm(wa)
print(f"\nleading canonical pair, rho = {s[0]:.4f}")
o=np.argsort(-np.abs(wa))
print("  global side, largest weights: " + "  ".join(f"{gname[k]} {wa[k]:+.3f}" for k in o[:6]))
print(f"  next two canonical correlations: {s[1]:.4f} {s[2]:.4f}")
