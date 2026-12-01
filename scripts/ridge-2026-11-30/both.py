import numpy as np, pandas as pd, os
from scipy.stats import mannwhitneyu, spearmanr
S=os.environ["S"]
K=pd.read_csv(f"{S}/kc8_join.csv").set_index("idx"); G=pd.read_csv(f"{S}/qbar_join.csv").set_index("idx")
D=K.copy(); D['rhat_kc8']=K.rhat; D['rhat_q12']=G.rhat
D['n_min']=D[['n_g','n_r']].min(1); D['g_frac']=D.n_g/D.n
D['n_g_pre_frac']=D.n_g_pre/D.n_g
bad_k=set(K.index[K.rhat>1.02]); bad_g=set(G.index[G.rhat>1.3])
both=sorted(bad_k&bad_g); print("bad in BOTH runs:",both)
print(D.loc[both,['name','rhat_kc8','rhat_q12','n','n_g','n_r','n_min','g_frac','n_g_pre','med_snr','x1','c','mwebv']].to_string(float_format=lambda v:f"{v:.3f}"))
print("\nrank of each within the 60 (1 = worst/lowest):")
for k in ['n','n_g','n_min','g_frac','n_g_pre','med_snr']:
    rk=D[k].rank()
    print(f"  {k:>9}: " + "  ".join(f"obj{o}={int(rk[o])}" for o in both))
print(f"\n  {'metric':>12} {'both median':>12} {'rest median':>12} {'MW p':>7}")
for k in ['n','n_g','n_r','n_min','g_frac','n_g_pre','n_g_pre_frac','med_snr','snr_sum','gap_g','z','mwebv','x1','c']:
    a=D.loc[both,k].to_numpy(float); b=D.drop(index=both)[k].to_numpy(float)
    print(f"  {k:>12} {np.median(a):12.3f} {np.median(b):12.3f} {mannwhitneyu(a,b).pvalue:9.3f}")
print("\nSpearman of the two runs' x_psi R-hat against band-balance metrics:")
for k in ['n_min','g_frac','n_g_pre_frac']:
    for lab,col in (("kc8",'rhat_kc8'),("Kc=12",'rhat_q12')):
        rho,p=spearmanr(D[k],D[col]); print(f"  {k:>12} vs {lab:>6}: rho {rho:+.3f}  p {p:.4f}")
rho,p=spearmanr(D.rhat_kc8,D.rhat_q12); print(f"\nR-hat agreement between the two runs: rho {rho:+.3f}  p {p:.4f}")
