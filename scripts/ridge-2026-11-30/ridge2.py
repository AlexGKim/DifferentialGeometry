import numpy as np, os
S=os.environ["S"]
X=np.load(f"{S}/x_kc8-k812-n60.npy"); cols=open(f"{S}/cols_kc8-k812-n60.txt").read().split("\n")
Y=X.reshape(-1,X.shape[2]); j=lambda c: cols.index(c)
def cond(idx, drop=0, lab=""):
    C=np.cov(Y[:,idx].T); w=np.linalg.eigvalsh(C)
    w=w[drop:] if drop else w                  # sum_to_zero blocks carry exact null directions
    s=np.sqrt(np.clip(w,0,None))
    print(f"  {lab:<38} rank used {len(w):3d}   sd range {s[-1]:.4f} .. {s[0]:.2e}   ratio {s[-1]/s[0]:,.1f}")
gl=[j(f"z_a.{i}") for i in range(1,8)]+[j(f"b_til.{i}") for i in range(1,8)]
dd=[j(f"d_dev.{i}") for i in range(1,61)]
xp=[j(f"x_psi_dev.{i}") for i in range(1,61)]
print("anisotropy, on the non-degenerate subspace (one null direction per sum_to_zero block):")
cond(gl, 0, "14 global coefficients")
cond(dd, 1, "d_dev (60 coords, 59 free)")
cond(gl+dd, 1, "globals + d_dev (74 coords, 73 free)")
cond(gl+dd+xp, 2, "globals + d_dev + x_psi_dev (134, 132)")
print("\nwidth of a coordinate relative to its own prior, and to its well-measured peers:")
box=40/np.sqrt(12)
xs=np.array([Y[:,j(f'x_psi.{o}')].std(ddof=1) for o in range(1,61)])
print(f"  x_psi posterior sd over 60 objects: median {np.median(xs):.3f}  range {xs.min():.3f} .. {xs.max():.3f}")
for o in (14,30,38):
    print(f"    object {o:2d}: sd {xs[o-1]:.3f} = {xs[o-1]/np.median(xs):.1f}x the median, {xs[o-1]/box:.3f} of the prior box's sd")
