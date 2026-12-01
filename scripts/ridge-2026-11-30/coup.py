import numpy as np, os
S=os.environ["S"]
X=np.load(f"{S}/x_kc8-k812-n60.npy"); cols=open(f"{S}/cols_kc8-k812-n60.txt").read().split("\n")
Y=X.reshape(-1,X.shape[2])                       # 2000 draws x P
ix=lambda pre,n: [cols.index(f"{pre}.{i}") for i in range(1,n+1)]
glob=ix("z_a",7)+ix("b_til",7)+[cols.index("b_0"),cols.index("mu_x_p"),cols.index("mu_x_psi"),cols.index("mu_delta"),cols.index("c_bar")]
perobj={p:ix(p,60) for p in ("x_psi_dev","x_p_dev","d_dev","c_dev","x_s","m_peak")}
def r2(y, Z):
    Z=np.column_stack([np.ones(len(y)),Z]); b,*_=np.linalg.lstsq(Z,y,rcond=None)
    res=y-Z@b; return 1-res.var()/y.var()
targets=[("z_a.1",cols.index("z_a.1")),("b_til.1",cols.index("b_til.1")),("b_til.5",cols.index("b_til.5")),
         ("mu_x_psi",cols.index("mu_x_psi")),("mu_delta",cols.index("mu_delta"))]
print("R^2 of each slow global coordinate regressed on the per-object blocks (kc8, 2000 draws)")
print(f"{'target':>10} " + " ".join(f"{p:>11}" for p in perobj) + f" {'all 360':>9} {'max|r| any':>11}")
for lab,j in targets:
    y=Y[:,j]; row=[]
    for p,idx in perobj.items(): row.append(r2(y,Y[:,idx]))
    allp=np.concatenate(list(perobj.values()))
    mr=max(abs(np.corrcoef(y,Y[:,k])[0,1]) for k in allp)
    print(f"{lab:>10} " + " ".join(f"{v:11.3f}" for v in row) + f" {r2(y,Y[:,allp]):9.3f} {mr:11.3f}")
print("\n(360 regressors on 2000 draws: a null R^2 of about 0.18 is expected by chance)")
# how much of the slowest posterior direction lives in the per-object block
C=np.cov(Y[:,glob+list(np.concatenate(list(perobj.values())))].T)
D=np.diag(1/np.sqrt(np.diag(C))); R=D@C@D
w,v=np.linalg.eigh(R); top=v[:,-1]; ng=len(glob)
print(f"top correlation eigenvector: {100*np.sum(top[:ng]**2):.1f}% of its norm^2 in the {ng} globals, "
      f"{100*np.sum(top[ng:]**2):.1f}% in the 360 per-object coords  (eigenvalue {w[-1]:.1f})")
