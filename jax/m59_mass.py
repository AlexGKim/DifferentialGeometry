import sys,json,numpy as np,pandas as pd; sys.path.insert(0,'.')
from dgsn_jax import build, make_logp
from mj_setup import offs_names, unc_rows
from modejump import make_G
import jax, jax.numpy as jnp
from jax.scipy.special import logsumexp
TD=build(json.load(open('../kc12/data_box50.json'))); lp,con,dim=make_logp(TD); N=TD['N_sn']; j=58
G=jnp.asarray(make_G(offs_names(TD),N,j)); n2=(G*G).sum(1)
f=jax.jit(lambda t,xr: lp(xr+t@G)); gf=jax.jit(jax.grad(f)); hf=jax.jit(jax.hessian(f)); fv=jax.jit(jax.vmap(f,in_axes=(0,None)))
def lm(t,xr):
    lam=1e-2; ft=f(t,xr)
    for _ in range(60):
        g=gf(t,xr); H=-hf(t,xr); H=0.5*(H+H.T); sc=jnp.sqrt(jnp.abs(jnp.diag(H))+1); Hs=H/sc[:,None]/sc[None]
        sh=max(0.,-float(jnp.linalg.eigvalsh(Hs).min()))+lam; st=jnp.linalg.solve(Hs+sh*jnp.eye(6),g/sc)/sc; tn=t+st; fn=f(tn,xr)
        if np.isfinite(fn) and fn>ft: t,ft,lam=tn,fn,lam/3
        else: lam*=10
    H=-hf(t,xr); H=0.5*(H+H.T); return t,float(ft),H
rng=np.random.default_rng(0)
def IS(mu,H,xr,kind,nu=3,s=1.5,M=1500):
    ev,V=np.linalg.eigh(np.asarray(H)); ev=np.maximum(ev,1e-6); L=V*np.sqrt(1/ev)*s
    z=rng.standard_normal((M,6))
    if kind=='t': w=rng.chisquare(nu,M)/nu; z=z/np.sqrt(w)[:,None]
    T=np.asarray(mu)+z@L.T
    ldet=np.sum(np.log(np.sqrt(1/ev)*s))
    if kind=='t':
        from scipy.special import gammaln
        q2=(z*z).sum(1); lq=gammaln((nu+6)/2)-gammaln(nu/2)-3*np.log(nu*np.pi)-ldet-(nu+6)/2*np.log1p(q2/nu)
    else: lq=-0.5*(z*z).sum(1)-3*np.log(2*np.pi)-ldet
    lpv=np.asarray(fv(jnp.asarray(T),xr)); lw=lpv-lq; lw=np.where(np.isfinite(lw),lw,-np.inf)
    w=np.exp(lw-lw.max()); ess=w.sum()**2/(w*w).sum()
    return float(logsumexp(jnp.asarray(lw))-np.log(M)), ess/M
for ch in ['a3','a2','f4']:
    x=jnp.asarray(unc_rows(TD,pd.read_csv(f'../kc12/{ch}/draws.csv').iloc[[300]])[0]); t=(x@G.T)/n2; xr=x-t@G
    res={}
    for lab,v in [('low',1.2),('high',3.9)]:
        t0=t.at[4].set(v/(1-1/N)); m,fm,H=lm(t0,xr)
        ev=np.linalg.eigvalsh(np.asarray(H))
        out=[lab,'x_psi %.2f'%(float(m[4])*(1-1/N)),'peak %.2f'%fm,'Laplace logmass %.2f'%(fm+3*np.log(2*np.pi)-0.5*np.sum(np.log(np.maximum(ev,1e-12)))),'min eig %.3g'%ev.min()]
        for k in ['gauss','t']:
            lm_,e=IS(m,H,xr,k); out.append('%s IS logmass %.2f ESS %.2f'%(k,lm_,e)); res[(lab,k)]=lm_
        print(ch,*out)
    print(ch,'log mass(high/low): gauss %.2f  t %.2f'%(res[('high','gauss')]-res[('low','gauss')],res[('high','t')]-res[('low','t')]))
