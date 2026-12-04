import sys,json,numpy as np,pandas as pd; sys.path.insert(0,'.')
from dgsn_jax import build, make_logp, unconstrain, csv_draw
from modejump import make_G, t_of, build_move
import jax, jax.numpy as jnp
def offs_names(TD):
    Ns=TD['N_sn']; nw=(TD['Ka']-1)+(TD['Kq']-1)+TD['Kc']+TD['Kpsi']
    sizes=[('w_coef',nw),('m_peak',Ns),('c_bar',1),('c_dev',Ns-1),('b_0',1),('x_s',Ns-1),('x_p_dev',Ns-1),('x_psi_dev',Ns-1),('mu_delta',1),('d_dev',Ns-1),('sigma_b',2)]
    return np.cumsum([0]+[n for _,n in sizes]), [k for k,_ in sizes]
def unc_rows(TD, D):
    X=[]
    for _,r in D.iterrows():
        p=csv_draw(r)
        for b in ['c_dev','x_s','x_p_dev','x_psi_dev','d_dev']: p[b]=p[b]-p[b].mean()
        X.append(unconstrain(TD,p))
    return np.array(X)
if __name__=='__main__':
    data, fA, fB, out = sys.argv[1:5]; j=13
    TD=build(json.load(open(data))); lp,con,dim=make_logp(TD)
    G=make_G(offs_names(TD), TD['N_sn'], j)
    XA=unc_rows(TD,pd.read_csv(fA).iloc[::20]); XB=unc_rows(TD,pd.read_csv(fB).iloc[::20])
    tA=np.array([t_of(G,x) for x in XA]); tB=np.array([t_of(G,x) for x in XB])
    print('tA mean',tA.mean(0).round(3),'sd',tA.std(0).round(3)); print('tB mean',tB.mean(0).round(3),'sd',tB.std(0).round(3))
    json.dump({'j':j,'tA0':tA.mean(0).tolist(),'tB0':tB.mean(0).tolist()},open(out,'w'))
    mv=build_move(lp,G,tA.mean(0),tB.mean(0)); key=jax.random.PRNGKey(0)
    for X,lab in [(XA,'from A'),(XB,'from B')]:
        x=jnp.asarray(X[5]); l=lp(x); acc=[]; inB=[]; pa=[]
        for i in range(60):
            key,k=jax.random.split(key); x,l,a,p=mv(k,x,l); acc.append(bool(a)); pa.append(float(p)); inB.append(float(t_of(G,np.asarray(x))[4]))
        print(lab,'accept %.2f mean pacc %.2f'%(np.mean(acc),np.mean(pa)),'x_psi t trace',np.round(inB[::6],2))
