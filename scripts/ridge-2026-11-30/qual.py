import json, numpy as np, pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from dgsn.data.sample import analysis_sample, stage3_sample
from dgsn.data.epochs import likelihood_epochs

names = stage3_sample(n_per_fifth=12)
print("stage3_sample(12):", len(names), "objects")
samp = analysis_sample()
eps = {n: likelihood_epochs(n, samp.loc[n].t0, samp.loc[n].redshift) for n in names}

# gate: the run's ragged index must reproduce from these names in this order
d = json.load(open("runs/kc8-k812-n60/data.json"))
pos, start, stop = 1, [], []
for n in names:
    k = len(eps[n]["dt"]); start.append(pos); stop.append(pos+k-1); pos += k
assert start == list(d["start"]) and stop == list(d["stop"]) and pos-1 == d["N"], "name order does not match the run"
print(f"gate: start/stop/N reproduce the run exactly (N = {d['N']})")

rows = []
for i, n in enumerate(names, 1):
    e = eps[n]; r = samp.loc[n]
    dt, f, sf, b = e["dt"], e["f"], e["sig_f"], e["band"]
    ph = dt/(1+e["z"]); snr = f/sf
    g, rr = b==1, b==2
    det = snr > 5
    def gap(mask):
        p = np.sort(ph[mask]);  return float(np.max(np.diff(p))) if p.size > 1 else np.nan
    near = np.abs(ph) < 10
    rows.append(dict(
        idx=i, name=n, n=len(dt), n_g=int(g.sum()), n_r=int(rr.sum()),
        n_g_pre=e["n_g_prepeak"], n_det=int(det.sum()), n_det_g=int((det&g).sum()),
        med_snr=float(np.median(snr)), max_snr=float(snr.max()),
        snr_sum=float(np.sqrt((snr**2).sum())),
        ph_min=float(ph.min()), ph_max=float(ph.max()),
        n_near=int(near.sum()), gap_g=gap(g), gap_r=gap(rr), gap_near=gap(near),
        z=float(r.redshift), mwebv=float(r.mwebv), x1=float(r.x1), c=float(r.c),
        m_bright=float(e["m_bright"]),
    ))
Q = pd.DataFrame(rows).set_index("idx")
Q.to_csv("/dev/stdout" if False else f"{__import__('os').environ.get('S','/tmp')}/qual.csv")
print(Q[['name','n','n_g','n_r','n_g_pre','n_det','med_snr','z','mwebv','x1']].head(5).to_string())
