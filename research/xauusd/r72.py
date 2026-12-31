"""72巡目: 1日の持ち方を、費用を引いた損益が一番良い並びで毎月選ぶ。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r59,r60,rb_sig as g
from numba import njit
from r61 import load,rates,SEG
from r63 import opens
from r64 import pnl,sh
MS=pd.date_range('2018-04-01','2026-11-01',freq='MS');CUT={'old':('2015-04-01','2021-07-01'),'22':('2021-07-01','2023-01-01'),'now':('2023-01-01','2026-12-01')}
def light(which):
    F,ms,w,st=load(which);N=r60.width(F);mo,_=opens(which,F);q=g.ny(ms);D=dict(ms=ms,st=st,N=N,O=mo,C=F.mc.values.astype(float),k=q.hour.values*2+q.minute.values//30,m=q.tz_localize(None).values.astype('datetime64[M]').astype('datetime64[ns]') if q.tz is not None else q.values.astype('datetime64[M]').astype('datetime64[ns]'));return D
def marks(D,dff,a,b):
    """30分の節目から次の節目までの動き÷値幅と、買いの金利÷値幅"""
    on=np.flatnonzero(np.r_[True,np.diff(D['k'])!=0]);nt,rt,_=r59.nights(D['ms'],dff);cn=np.cumsum(np.nan_to_num(np.r_[0,(D['C']*rt)[:-1]]*nt/36500));p=D['O'][on];N=D['N'][on];i,j=on[:-1],on[1:]
    X=pd.DataFrame(dict(t=pd.to_datetime(D['ms'][i],unit='ms'),k=D['k'][i],r=np.diff(p)/N[:-1],f=(cn[j]-cn[i])/N[:-1],N=N[:-1]));return X[(X.t>=a)&(X.t<b)&np.isfinite(X.r)&(X.N>0)]
@njit
def best(up,dn,c):
    """up,dn: 買い・売りの枠ごとの損益(1日あたり)。輪につないだ最良の並び"""
    n=len(up);bv=-1e18;bp=np.zeros(n)
    for s0 in range(3):
        V=np.full(3,-1e18);V[s0]=0.;B=np.zeros((n,3),np.int64)
        for k in range(n):
            if k:
                U=np.full(3,-1e18)
                for s in range(3):
                    for q in range(3):
                        v=V[q]-c*abs(s-q)
                        if v>U[s]: U[s]=v;B[k,s]=q
                V=U
            V=V+np.array([dn[k],0.,up[k]])
        for s in range(3):
            v=V[s]-c*abs(s-s0)
            if v>bv+1e-15:
                bv=v;x=s
                for k in range(n-1,-1,-1): bp[k]=x-1;x=B[k,x]
    return bv,bp
def prof(X):
    n=X.t.dt.normalize().nunique();G=X.groupby('k');r=G.r.sum().reindex(range(48)).fillna(0.).values;c=G.size().reindex(range(48)).fillna(0).values;f=G.f.sum().reindex(range(48)).fillna(0.).values;return (r-r.sum()*c/c.sum())/n,f/n
def choose(X,m,shrink):
    a,h=m-pd.DateOffset(months=36),m-pd.DateOffset(months=18);Y=X[(X.t>=a)&(X.t<m)];r,f=prof(Y)
    if shrink: u,v=prof(Y[Y.t<h])[0],prof(Y[Y.t>=h])[0];r=np.where(u*v>0,np.sign(u)*np.minimum(np.abs(u),np.abs(v)),0.)
    c=.0053 if m<pd.Timestamp('2021-10-01') else 200/Y.N.iloc[-1];return best(r-f,-r,c)[1]
def lay(D,S,sh_=0):
    u=np.unique(D['m']);T=np.array([np.roll(S.get(pd.Timestamp(m),np.zeros(48)),sh_) for m in u]);return T[np.searchsorted(u,D['m']),D['k']]*np.where(D['N']>0,1/np.where(D['N']>0,D['N'],1),0.)
def build():
    dff=rates();D={k:light(k) for k in CUT};X=pd.concat([marks(D[k],dff,*CUT[k]) for k in CUT],ignore_index=True);assert X.t.is_monotonic_increasing;return dff,D,X
f=lambda D,w,dff,a,b,c=200.,s=False:round(sh(pnl(D,w,dff,a,b,c,s)),2)
def report(D,w,dff): return {k:f(D['now'],w['now'],dff,'2023-01-31' if k in('最後','全') else a,b) for k,a,b in SEG},f(D['22'],w['22'],dff,'2021-10-01','2023-01-01')
if __name__=='__main__':
    r=np.random.default_rng(0)   # 総当たりとの照合
    import itertools
    for _ in range(20):
        u,d=r.normal(size=(2,7));c=.4;z=max(sum((u[k] if p[k]>0 else d[k] if p[k]<0 else 0)-c*abs(p[k]-p[k-1]) for k in range(7)) for p in itertools.product((-1,0,1),repeat=7));v,p=best(u,d,c);assert abs(z-v)<1e-9 and abs(sum((u[k] if p[k]>0 else d[k] if p[k]<0 else 0)-c*abs(p[k]-p[k-1]) for k in range(7))-v)<1e-9
    dff,D,X=build();print('節目',len(X),X.groupby(X.t.dt.year).size().to_dict());R={}
    for nm,sk in(('A',False),('B',True)):
        S={m:choose(X,m,sk) for m in MS};w={k:lay(D[k],S) for k in CUT};R[nm]=(S,w);old=f(D['old'],w['old'],dff,'2018-04-01','2021-07-01',.0053,True);seg,v=report(D,w,dff);R[nm]+=(old,seg,v)
        print(nm,'以前',old,seg,'費用0',f(D['now'],w['now'],dff,'2023-01-31','2026-12-01',0.),'21-22',v,'1日の変更回数(年)',{y:round(float(np.mean([np.abs(np.diff(np.r_[s[-1],s])).sum() for m,s in S.items() if m.year==y])),1) for y in range(2018,2027)})
        for m in ('2018-04-01','2021-10-01','2023-07-01','2025-01-01','2026-06-01'): print('  ',m,''.join('-0+'[int(x)+1] for x in S[pd.Timestamp(m)]))
        y=pd.concat([pnl(D[k],w[k],dff,a,b,200.) for k,a,b in(('22','2021-10-01','2023-01-01'),('now','2023-01-31','2026-12-01'))]);print('   年ごと',{int(k):round(sh(u),2) for k,u in y.groupby(y.index.year)})
    nm=max(R,key=lambda n:R[n][2]);S,w,old,seg,v=R[nm];z=np.array([f(D['now'],lay(D['now'],S,s),dff,'2023-01-31','2026-12-01') for s in range(1,48)]);p=float((z<seg['全']).mean()*100);y=pnl(D['now'],w['now'],dff,'2023-01-31','2026-12-01',200.);y0=pnl(D['now'],np.load(g.R+'rb_sig.npz')['w'],dff,'2023-01-31','2026-12-01',200.)
    print('本番',nm,'ずらした47通り 中央',round(float(np.median(z)),2),'最大',z.max(),'順位',round(p,1),'今の組との相関',round(float(y.corr(y0)),2));np.savez(g.R+'r72.npz',**w)
    print('★' if seg['全']>=.7 and sum(seg[k]>0 for k in seg if k!='全')>=4 and v>0 and p>=95 else '通過なし');print('終了')
