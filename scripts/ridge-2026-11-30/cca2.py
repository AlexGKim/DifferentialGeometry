import numpy as np, os
S=os.environ["S"]
X=np.load(f"{S}/x_kc8-k812-n60.npy"); cols=open(f"{S}/cols_kc8-k812-n60.txt").read().split("\n")
j=lambda c: cols.index(c)
gl=[j(f"{p}.{i}") for p,n in (("z_a",7),("b_til",7)) for i in range(1,n+1)]
def freeblk(Y,pre,n):
    V=Y[:,[j(f"{pre}.{i}") for i in range(1,n+1)]]
    Q,_=np.linalg.qr(np.ones((n,1))); P=np.eye(n)-Q@Q.T
    w,U=np.linalg.eigh(P); return V@U[:,w>0.5]
def fit(A,B,k=3):
    A=A-A.mean(0); B=B-B.mean(0)
    Qa,Ra=np.linalg.qr(A); Qb,Rb=np.linalg.qr(B)
    U,s,Vt=np.linalg.svd(Qa.T@Qb)
    Wa=np.linalg.solve(Ra,U[:,:k]); Wb=np.linalg.solve(Rb,Vt[:k].T)
    return Wa,Wb,s[:k]
def corr(a,b): return abs(np.corrcoef(a,b)[0,1])
print("train on chains {1,2}, evaluate the SAME directions on chains {3,4}  (and swapped)")
print(f"{'block':>11} {'mode':>5} {'in-sample':>10} {'held-out':>9} {'swapped':>8}")
for pre,n in (("d_dev",60),("x_s",60),("x_p_dev",60),("x_psi_dev",60),("c_dev",60)):
    out=[]
    for tr,te in (((0,1),(2,3)),((2,3),(0,1))):
        Ytr=X[list(tr)].reshape(-1,X.shape[2]); Yte=X[list(te)].reshape(-1,X.shape[2])
        Wa,Wb,s=fit(Ytr[:,gl],freeblk(Ytr,pre,n))
        Atr,Btr=Ytr[:,gl]@Wa, freeblk(Ytr,pre,n)@Wb
        Ate,Bte=Yte[:,gl]@Wa, freeblk(Yte,pre,n)@Wb
        out.append((s,[corr(Atr[:,k],Btr[:,k]) for k in range(3)],[corr(Ate[:,k],Bte[:,k]) for k in range(3)]))
    for k in range(3):
        print(f"{pre if k==0 else '':>11} {k+1:5d} {out[0][1][k]:10.3f} {out[0][2][k]:9.3f} {out[1][2][k]:8.3f}")
# null: shuffle the per-object block's draw order to break the pairing, keep dimensions
rng=np.random.default_rng(1)
Y=X.reshape(-1,X.shape[2]); B=freeblk(Y,"d_dev",60)
pm=rng.permutation(len(Y))
Wa,Wb,s=fit(Y[:,gl],B[pm]); print(f"\nnull (per-object rows permuted): leading canonical correlation {s[0]:.3f}")
