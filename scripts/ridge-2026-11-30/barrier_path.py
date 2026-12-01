import json, os, subprocess, numpy as np, pandas as pd
S=os.environ["S"]; RUN="qbar-gfix-k812-n60"; N=60
PAR=[("w_coef",38),("m_peak",N),("c_bar",0),("c_dev",N),("b_0",0),("x_s",N),
     ("mu_x_p",0),("x_p_dev",N),("mu_x_psi",0),("x_psi_dev",N),("mu_delta",0),
     ("d_dev",N),("sigma_b",2)]
STZ={"c_dev","x_s","x_p_dev","x_psi_dev","d_dev"}
cols=[]
for p,k in PAR: cols += [p] if k==0 else [f"{p}.{i}" for i in range(1,k+1)]
cols.append("x_psi.14")
M={}
for ch in (1,2,3,4):
    df=pd.read_csv(f"runs/{RUN}/hier_rot-{ch}.csv", comment='#', usecols=cols)[cols]
    M[ch]=df.iloc[500:1000].mean().to_numpy(float)
    print(f"chain {ch} mean x_psi.14 = {M[ch][-1]:+.4f}")
def to_json(v, path):
    d={}; i=0
    for p,k in PAR:
        if k==0: d[p]=float(v[i]); i+=1
        else:
            x=np.array(v[i:i+k],dtype=float); i+=k
            if p in STZ: x=x-x.mean()
            d[p]=x.tolist()
    json.dump(d, open(path,"w"))
def lp(v, tag):
    f=f"{S}/bar/p_{tag}.json"; to_json(v,f)
    o=f"{S}/bar/o_{tag}.csv"
    r=subprocess.run(["./stan/hier_rot","log_prob",f"constrained_params={f}","jacobian=1",
                      "data",f"file=runs/{RUN}/data.json","output",f"file={o}"],
                     capture_output=True, text=True)
    if r.returncode!=0: print(r.stdout[-600:], r.stderr[-600:]); raise SystemExit(1)
    rows=[l for l in open(o) if not l.startswith('#')]
    return float(rows[1].split(',')[0])
ts=np.round(np.linspace(0,1,21),3)
A,B,C=M[1][:-1],M[2][:-1],M[3][:-1]
ix=[i for i,c in enumerate(cols[:-1]) if c.startswith("x_psi_dev.")]
out={}
for lab,end,only in (("full_1to2",B,None),("xpsi_1to2",B,ix),("full_1to3",C,None),("xpsi_1to3",C,ix)):
    vals=[]
    for t in ts:
        v=A.copy()
        if only is None: v=(1-t)*A+t*end
        else: v[only]=(1-t)*A[only]+t*end[only]
        vals.append(lp(v,f"{lab}_{t}"))
    out[lab]=np.array(vals)
    print(f"\n{lab}: lp along the path")
    print("   t    " + " ".join(f"{t:7.2f}" for t in ts))
    print("   lp   " + " ".join(f"{x-max(vals[0],vals[-1]):7.1f}" for x in vals))
    base=max(vals[0],vals[-1]); print(f"   ends {vals[0]:.2f} / {vals[-1]:.2f}   min {min(vals):.2f}   barrier {base-min(vals):.2f} nats")
np.save(f"{S}/bar/paths.npy", np.vstack([out[k] for k in out]))
