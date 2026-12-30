"""Ensemble: 27 neighbouring settings vote; lots follow the share of votes. No single tuned point."""
import sys;from fin import *
def ens(sh=0,minv=.01,volsz=True):
    V=sum(sig2(M,F,E,X,t,c,d,9.,'noNY','flat')[0] for t,c,d in NB)/27;a=np.abs(V);d=np.where(a>=minv,np.sign(V),0);z=np.clip(.5+a,.5,1.5) if volsz else np.ones_like(a);s=np.abs(X)
    return tuple(np.roll(x,120*sh,0) for x in(d,s,z)) if sh else (d,s,z)
def go2(s,risk=.01,only=None,reset=True,N=1):return run(M,[s],[[.75,1.5,.5,N,0,0,0,120,1.,12]],k=risk*4.76,rmax=risk,only=only,reset=reset)
def show(nm,m,l):a=P(l);print(f'{nm:26s} mean {m.ret.mean():+.2%}',np.round(100*m.ret.to_numpy(),1),f'>=4% {(m.ret>=.04).sum()} pips {a[0]:+.1f}/{a[1]:+.1f} win {a[2]:.1f} n {a[3]:.1f} wd {m.wd.min():.2%} eq {m.min_eq.min():.3f} risk {m.risk.max():.2%}')
if __name__=='__main__':
    for mv in(.01,.2,.35,.5,.7):
        for z in(True,False):show(f'min vote {mv} size {z}',*go2(ens(0,mv,z)))
    s=ens(0,.5);show('3 units',*go2(s,N=3));show('JPY',*go2(s,only=J));show('nonJPY',*go2(s,only=~J));show('no reset',*go2(s,reset=False));show('risk .63%',*go2(s,risk=.0063))
    m,l=go2(s);x=l[:,4]/M.pip[(l[:,2]%28).astype(int)];mo=M.t[l[:,0].astype(int)].month
    for k in range(1,10):y=x[mo==k];print(k,f'{y[y>0].mean():+.1f}/{y[y<=0].mean():+.1f} avg {y.mean():+.1f} n {len(y)} win {100*(y>0).mean():.1f}')
    k=[go2(ens(q,.5))[0].ret.mean() for q in range(5,35)];print('shifted: mean %.4f max %.4f'%(np.mean(k),max(k)));wk=(M.t[l[:,0].astype(int)].normalize()-pd.to_timedelta(M.t[l[:,0].astype(int)].dayofweek,unit='D')).strftime('%m-%d');g=pd.Series(l[:,4]/l[:,6]).groupby(np.asarray(wk)).sum().sort_values(ascending=False);print('weeks',len(g),'pos',(g>0).sum(),'total',g.sum().round(1),g.head(3).round(1).to_dict())
