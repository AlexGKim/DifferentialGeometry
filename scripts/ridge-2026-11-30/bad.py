import numpy as np, pandas as pd, os
from scipy.stats import mannwhitneyu
S=os.environ["S"]
metrics=['n','n_g','n_r','n_g_pre','n_det','med_snr','max_snr','snr_sum','ph_min','ph_max',
         'gap_g','gap_near','z','mwebv','x1','c','m_bright']
for tag,f,thr in (("qbar-gfix (Kc=12)","qbar_join.csv",1.3),("kc8 (Kc=8)","kc8_join.csv",1.02)):
    D=pd.read_csv(f"{S}/{f}").set_index("idx")
    bad=D.index[D.rhat>thr]
    print(f"\n=== {tag}: objects with x_psi R-hat > {thr}: {list(bad)}  ({len(bad)} of 60)")
    print(D.loc[bad,['name','rhat','absmean','sd','n','n_g','n_r','n_g_pre','n_det','med_snr','z','mwebv','x1','c']].to_string(
        float_format=lambda v: f"{v:.3f}"))
    print(f"\n  {'metric':>10} {'bad median':>11} {'rest median':>12} {'rest 10-90%':>20} {'MW p':>7}")
    for k in metrics+['absmean','sd']:
        a=D.loc[bad,k].to_numpy(float); b=D.drop(index=bad)[k].to_numpy(float)
        a=a[np.isfinite(a)]; b=b[np.isfinite(b)]
        if a.size==0: continue
        p=mannwhitneyu(a,b).pvalue
        lo,hi=np.percentile(b,[10,90])
        print(f"  {k:>10} {np.median(a):11.3f} {np.median(b):12.3f}   {lo:8.3f} {hi:8.3f} {p:9.3f}")
