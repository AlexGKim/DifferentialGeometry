import numpy as np, os
S=os.environ["S"]
X=np.load(f"{S}/x_kc8-k812-n60.npy"); cols=open(f"{S}/cols_kc8-k812-n60.txt").read().split("\n")
Y=X.reshape(-1,X.shape[2])
j=lambda c: cols.index(c)
PRIOR_BOX=20*2/np.sqrt(12)          # sd of uniform(-20,20)
print("posterior sd against the width the PRIOR alone would give")
print(f"{'coordinate':>14} {'post sd':>8} {'prior sd':>9} {'ratio':>7}   reading")
rows=[("z_a.1",1.0),("z_a.3",1.0),("b_til.1",1.0),("b_til.5",1.0)]
for c,ps in rows:
    s=Y[:,j(c)].std(ddof=1); print(f"{c:>14} {s:8.3f} {ps:9.3f} {s/ps:7.3f}   {'data-constrained' if s/ps<0.5 else 'prior-dominated'}")
for o in (14,30,2,21,60):
    s=Y[:,j(f'x_psi.{o}')].std(ddof=1)
    print(f"{'x_psi.'+str(o):>14} {s:8.3f} {PRIOR_BOX:9.3f} {s/PRIOR_BOX:7.3f}   {'data-constrained' if s/PRIOR_BOX<0.5 else 'prior-dominated'}")
# anisotropy of the global coefficient block: how long and how narrow
gl=[j(f"z_a.{i}") for i in range(1,8)]+[j(f"b_til.{i}") for i in range(1,8)]
C=np.cov(Y[:,gl].T); w=np.linalg.eigvalsh(C)
print(f"\nglobal coefficient block (14 coords): posterior sd along principal axes")
print("   " + " ".join(f"{np.sqrt(v):.3f}" for v in w[::-1]))
print(f"   longest/shortest = {np.sqrt(w[-1]/w[0]):.1f}   (an isotropic posterior would be 1.0)")
# same including d_dev, to show the coupling lengthens the long axis
gd=gl+[j(f"d_dev.{i}") for i in range(1,61)]
C2=np.cov(Y[:,gd].T); w2=np.linalg.eigvalsh(C2)
print(f"with d_dev adjoined (74 coords): longest/shortest = {np.sqrt(w2[-1]/w2[0]):.1f}")
