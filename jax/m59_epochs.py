import sys,json,inspect,numpy as np,pandas as pd; sys.path.insert(0,'.')
import dgsn_jax as DJ
from dgsn_jax import build, make_logp
from mj_setup import offs_names, unc_rows
from modejump import make_G
import modejump_all as MA
import jax, jax.numpy as jnp
src=inspect.getsource(DJ.one_sn).replace('def one_sn(','def one_sn_ep(').replace(
 "return -0.5 * jnp.sum(jnp.where(mask, jnp.exp(lw) * ((f - fhat) ** 2 / V + jnp.log(V)), 0.0))",
 "return jnp.where(mask, jnp.exp(lw), 0.0), (f - fhat) / jnp.sqrt(V), -0.5 * jnp.where(mask, jnp.exp(lw) * ((f - fhat) ** 2 / V + jnp.log(V)), 0.0), dt, isg")
ns={}; exec(src, DJ.__dict__, ns); one_sn_ep=ns['one_sn_ep']
TD=build(json.load(open('../kc12/data_box50.json'))); lp,con,dim=make_logp(TD); N=TD['N_sn']; j=58
G=jnp.asarray(make_G(offs_names(TD),N,j)); n2=(G*G).sum(1)
f=jax.jit(lambda t,xr: lp(xr+t@G)); gf=jax.jit(jax.grad(f)); hf=jax.jit(jax.hessian(f))
def lm(t,xr):
    lam=1e-2; ft=f(t,xr)
    for _ in range(60):
        g=gf(t,xr); H=-hf(t,xr); H=0.5*(H+H.T); sc=jnp.sqrt(jnp.abs(jnp.diag(H))+1); Hs=H/sc[:,None]/sc[None]
        sh=max(0.,-float(jnp.linalg.eigvalsh(Hs).min()))+lam; st=jnp.linalg.solve(Hs+sh*jnp.eye(6),g/sc)/sc; tn=t+st; fn=f(tn,xr)
        if np.isfinite(fn) and fn>ft: t,ft,lam=tn,fn,lam/3
        else: lam*=10
    return t
glob,_=MA.make_obj_lp(TD,con)
TDj={k:(jnp.asarray(v) if isinstance(v,np.ndarray) else v) for k,v in TD.items()}
sq=np.sqrt(TD['vhi']-TD['vlo'])
def epochs(x):
    p,_=con(x); g=glob(x)
    sfr=0.4*np.log(10)*g['sig'][TDj['bidx'][j]]
    return one_sn_ep(TDj,TDj['dt'][j],TDj['f'][j],TDj['sig_f'][j],TDj['isg'][j],sfr,TDj['mask'][j],TDj['z'][j],
        p['m_peak'][j],g['cbar']+p['c_dev'][j],p['x_s'][j]+g['b0']/sq,p['x_p_dev'][j],p['x_psi_dev'][j],g['mu']+p['d_dev'][j],
        g['d0']+p['x_psi_dev'][j]*g['c0'],g['a'],g['b'],g['c'],g['d'])
x=jnp.asarray(unc_rows(TD,pd.read_csv('../kc12/a2/draws.csv').iloc[[300]])[0]); t=(x@G.T)/n2; xr=x-t@G
R={}
for lab,v in [('low',1.2),('high',3.9)]:
    m=lm(t.at[4].set(v/(1-1/N)),xr); R[lab]=[np.asarray(a) for a in epochs(xr+m@G)]; print(lab,'x_psi %.2f total obj ll %.2f'%(float(m[4])*(1-1/N),R[lab][2].sum()))
w,rl,lll,dt,isg=R['low']; _,rh,llh,_,_=R['high']; msk=w>0
d=(llh-lll)[msk]; o=np.argsort(-np.abs(d))
print('n epochs',msk.sum(),'total dll high-low %.2f'%d.sum())
print('top 10 epochs |dll|:'); 
for i in o[:10]: k=np.where(msk)[0][i]; print('  dt %7.1f band %s taper %.2f  resid low %+.2f high %+.2f  dll %+.2f'%(dt[k],'g' if isg[k] else 'r',w[k],rl[k],rh[k],d[i]))
print('share of |dll| in top 5: %.2f; top 10: %.2f'%(np.abs(d[o[:5]]).sum()/np.abs(d).sum(),np.abs(d[o[:10]]).sum()/np.abs(d).sum()))
print('max |resid| low %.1f high %.1f; n |resid|>3: low %d high %d'%(np.abs(rl[msk]).max(),np.abs(rh[msk]).max(),(np.abs(rl[msk])>3).sum(),(np.abs(rh[msk])>3).sum()))
