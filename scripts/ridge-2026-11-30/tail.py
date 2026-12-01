import numpy as np, re
import os
S = os.environ.get("S", os.getcwd())   # cache dir; path-only change from the run copy
r,rb,rt=np.load(f"{S}/rhat.npy")
cols=open(f"{S}/rhat_cols.txt").read().split("\n")
blk=[re.sub(r'\.\d+$','',c) for c in cols]
alias={'a_rel','x_p_rel','x_psi_rel','x_psi_bar_rel','x_p_bar_rel','w_coef','c_rel'}
ok=np.isfinite(r)
keepmask=np.array([b not in alias for b in blk])&ok
print(f"de-aliased quantities: {keepmask.sum()} (dropped {int(ok.sum()-keepmask.sum())} duplicate columns)")
for t in (1.02,1.05,1.08,1.1):
    print(f"  > {t}: {(r[keepmask]>t).sum()}")
hi=[(r[j],cols[j]) for j in range(len(cols)) if keepmask[j] and r[j]>1.05]
hi.sort(reverse=True)
from collections import Counter
print("\n>1.05, de-aliased, by block:", dict(Counter(re.sub(r'\.\d+$','',c) for _,c in hi)))
print("members:", ", ".join(f"{c}({v:.3f})" for v,c in hi))
# object overlap between d_dev and delta_t tails
def idx(b,thr=1.05): return {int(c.split('.')[1]) for j,c in enumerate(cols) if blk[j]==b and ok[j] and r[j]>thr}
dd,dt=idx('d_dev'),idx('delta_t')
print(f"\nd_dev >1.05 objects ({len(dd)}): {sorted(dd)}")
print(f"delta_t >1.05 objects ({len(dt)}): {sorted(dt)}")
print(f"overlap: {len(dd&dt)} -> {sorted(dd&dt)}")
# bulk vs tail dominance over the >1.05 set
j=[k for k in range(len(cols)) if keepmask[k] and r[k]>1.05]
print(f"\nof {len(j)} de-aliased coords >1.05: bulk-driven {sum(1 for k in j if rb[k]>=rt[k])}, tail-driven {sum(1 for k in j if rt[k]>rb[k])}")
print(f"  median R-hat_bulk {np.median(rb[j]):.4f}   median R-hat_tail {np.median(rt[j]):.4f}")
print(f"  max  R-hat_tail over ALL quantities: {np.nanmax(rt[ok]):.4f} at {cols[int(np.nanargmax(np.where(ok,rt,-1)))]}")
