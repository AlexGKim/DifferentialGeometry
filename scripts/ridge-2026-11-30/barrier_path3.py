import json, os, subprocess, numpy as np, pandas as pd
S=os.environ["S"]; N=60
PAR=[("w_coef",None),("m_peak",N),("c_bar",0),("c_dev",N),("b_0",0),("x_s",N),
     ("mu_x_p",0),("x_p_dev",N),("mu_x_psi",0),("x_psi_dev",N),("mu_delta",0),
     ("d_dev",N),("sigma_b",2)]
STZ={"c_dev","x_s","x_p_dev","x_psi_dev","d_dev"}
def setup(run, nw):
    par=[(p,(nw if k is None else k)) for p,k in PAR]
    cols=[]
    for p,k in par: cols += [p] if k==0 else [f"{p}.{i}" for i in range(1,k+1)]
    return par, cols
def to_json(par, v, path):
    d={}; i=0
    for p,k in par:
        if k==0: d[p]=float(v[i]); i+=1
        else:
            x=np.array(v[i:i+k],float); i+=k
            if p in STZ: x=x-x.mean()
            d[p]=x.tolist()
    json.dump(d, open(path,"w"))
def lp(run, par, v, tag):
    f=f"{S}/bar/z_{tag}.json"; to_json(par,v,f); o=f"{S}/bar/y_{tag}.csv"
    r=subprocess.run(["./stan/hier_rot","log_prob",f"constrained_params={f}","jacobian=1",
                      "data",f"file=runs/{run}/data.json","output",f"file={o}"],capture_output=True,text=True)
    if r.returncode!=0: print(r.stdout[-400:],r.stderr[-400:]); raise SystemExit(1)
    return float([l for l in open(o) if not l.startswith('#')][1].split(',')[0])

def profile(run, nw, obj, cha, chb, ts, tag, drawa=None, drawb=None):
    par,cols=setup(run,nw); IX={c:i for i,c in enumerate(cols)}
    ex=["lp__","divergent__",f"x_psi.{obj}"]
    def pick(ch, which):
        d=pd.read_csv(f"runs/{run}/hier_rot-{ch}.csv",comment='#',usecols=cols+ex).iloc[500:1000].reset_index(drop=True)
        ok=d.divergent__==0; sub=d[ok] if ok.sum()>20 else d
        j=sub.index[which] if which is not None else (sub.lp__-sub.lp__.median()).abs().idxmin()
        return d.loc[j,cols].to_numpy(float), float(d.loc[j,"lp__"]), float(d.loc[j,f"x_psi.{obj}"])
    A,la,xa=pick(cha,drawa); B,lb,xb=pick(chb,drawb)
    j=IX[f"x_psi_dev.{obj}"]; jall=[IX[f"x_psi_dev.{i}"] for i in range(1,N+1)]
    vals=[]
    for t in ts:
        v=A.copy(); dd=t*(B[j]-A[j]); v[j]=A[j]+dd
        for q in jall:
            if q!=j: v[q]=A[q]-dd/(N-1)
        vals.append(lp(run,par,v,f"{tag}_{t:.4f}"))
    vals=np.array(vals); worse=min(vals[0],vals[-1]); bar=worse-vals.min()
    print(f"\n{run}  object {obj}  chain {cha}(x_psi {xa:+.3f}) -> {chb}(x_psi {xb:+.3f})   {len(ts)} points")
    print("   t  "+" ".join(f"{t:6.2f}" for t in ts)); print("  dlp "+" ".join(f"{x-worse:6.1f}" for x in vals))
    print(f"   ends {vals[0]:.2f} / {vals[-1]:.2f}   barrier {bar:.2f} nats at t={ts[int(vals.argmin())]:.3f}")
    return bar
t21=np.linspace(0,1,21); t41=np.linspace(0,1,41)
print("=== Kc = 12, the three objects with disjoint x_psi")
b={}
b['14_21']=profile("qbar-gfix-k812-n60",38,14,3,2,t21,"o14a")
b['14_41']=profile("qbar-gfix-k812-n60",38,14,3,2,t41,"o14b")
b['38']   =profile("qbar-gfix-k812-n60",38,38,2,3,t21,"o38")
b['30']   =profile("qbar-gfix-k812-n60",38,30,2,1,t21,"o30")
print("\n=== controls")
b['ctl_same']=profile("qbar-gfix-k812-n60",38,14,3,3,t21,"ctl1",drawa=0,drawb=-1)
b['ctl_kc8'] =profile("kc8-k812-n60",34,14,1,3,t21,"ctl2")
print("\nsummary (nats):", {k:round(v,2) for k,v in b.items()})
print(f"two resolutions on object 14: {b['14_21']:.2f} (21 pts) vs {b['14_41']:.2f} (41 pts)")
