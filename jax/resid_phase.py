import sys,json,inspect,numpy as np,pandas as pd; sys.path.insert(0,'.')
import dgsn_jax as DJ
from dgsn_jax import build, make_logp
from mj_setup import unc_rows
import modejump_all as MA
import jax, jax.numpy as jnp
src=inspect.getsource(DJ.one_sn).replace('def one_sn(','def one_sn_ep(').replace(
 "return -0.5 * jnp.sum(jnp.where(mask, jnp.exp(lw) * ((f - fhat) ** 2 / V + jnp.log(V)), 0.0))",
 "return jnp.where(mask, jnp.exp(lw), 0.0), (f - fhat) / jnp.sqrt(V), (dt - delta_t) / (1 + z), isg")
ns={}; exec(src, DJ.__dict__, ns); one=ns['one_sn_ep']
def run(datafile, draws):
    TD=build(json.load(open(datafile))); lp,con,dim=make_logp(TD); glob,_=MA.make_obj_lp(TD,con)
    TDj={k:(jnp.asarray(v) if isinstance(v,np.ndarray) else v) for k,v in TD.items()}; sq=np.sqrt(TD['vhi']-TD['vlo'])
    v=jax.vmap(lambda *a: one(TDj,*a),in_axes=(0,)*14+(None,)*4)
    @jax.jit
    def ep(x):
        p,_=con(x); g=glob(x); sfr=0.4*np.log(10)*g['sig'][TDj['bidx']]
        return v(TDj['dt'],TDj['f'],TDj['sig_f'],TDj['isg'],sfr,TDj['mask'],TDj['z'],p['m_peak'],g['cbar']+p['c_dev'],p['x_s']+g['b0']/sq,
                 p['x_p_dev'],p['x_psi_dev'],g['mu']+p['d_dev'],g['d0']+p['x_psi_dev']*g['c0'],g['a'],g['b'],g['c'],g['d'])
    X=unc_rows(TD,draws); W=[];Rr=[];P=[]
    for x in X:
        w,r,ph,isg=[np.asarray(a) for a in ep(jnp.asarray(x))]; W.append(w); Rr.append(r); P.append(ph)
    w=np.mean(W,0); r=np.mean(Rr,0); ph=np.mean(P,0); m=w>0.5
    return r[m], ph[m], np.asarray(isg)[m], np.where(m)[0]
bins=[-25,-15,-10,-5,0,10,20,40,80]
for lab,df,runs in [('Gaussian K=12 (f)','../kc12/data_box50.json',['f1','f2','f3']),('Student-t nu=4 K=12','../kc12/data_nu4.json',['t41','t42','t43','t44'])]:
    D=pd.concat([pd.read_csv(f'../kc12/{r}/draws.csv').iloc[::60] for r in runs])
    r,ph,isg,_=run(df,D)
    print(lab,'n epochs',len(r),'frac |r|>3 %.3f'%(np.abs(r)>3).mean())
    for b0,b1 in zip(bins[:-1],bins[1:]):
        s=(ph>=b0)&(ph<b1)
        if s.sum(): print('  phase [%4d,%4d) n %4d  mean r %+.2f  rms %.2f  frac|r|>3 %.3f'%(b0,b1,s.sum(),r[s].mean(),np.sqrt((r[s]**2).mean()),(np.abs(r[s])>3).mean()))
