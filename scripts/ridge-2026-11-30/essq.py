import numpy as np, pandas as pd, os
from scipy.stats import spearmanr
S=os.environ["S"]
K=pd.read_csv(f"{S}/kc8_join.csv").set_index("idx"); G=pd.read_csv(f"{S}/qbar_join.csv").set_index("idx")
D=K.copy(); D['ess_k']=K.ess; D['ess_g']=G.ess; D['rh_k']=K.rhat; D['rh_g']=G.rhat
D['n_min']=np.minimum(D.n_g,D.n_r)
print("cross-run reproducibility of the per-object statistic (n=60):")
for a,b,lab in (('rh_k','rh_g','R-hat'),('ess_k','ess_g','bulk ESS')):
    rho,p=spearmanr(D[a],D[b]); print(f"   {lab:>9}: rho {rho:+.3f}  p {p:.4f}")
print("\nbulk ESS of x_psi vs quality (rho, p):")
for k in ['n','n_g','n_r','n_min','n_g_pre','med_snr','snr_sum','gap_g','z','mwebv','x1','c','absmean','sd']:
    r1,p1=spearmanr(D[k],D.ess_k); r2,p2=spearmanr(D[k],D.ess_g)
    print(f"   {k:>9}  kc8 {r1:+.3f} ({p1:.3f})   Kc=12 {r2:+.3f} ({p2:.3f})")
print("\nESS summary: kc8 median %.0f (min %.0f)   Kc=12 median %.0f (min %.0f)  of 2000 draws"
      % (D.ess_k.median(), D.ess_k.min(), D.ess_g.median(), D.ess_g.min()))
