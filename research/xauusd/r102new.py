"""102巡目③: 101巡目の組を、使っていない期間(2021-10〜2022-12、2026-12)の口座に当てる。設定は揺れ18%・下限0に固定"""
import glob,numpy as np,pandas as pd,base,r59,r60,r63,r65,r76,r100,rb_sig as g
from r64 import pnl,sh
dff,D,U,V,W=base.get();A0,A2='2015-04-01','2021-07-01';sd=lambda w:pnl(D['old'],w,dff,A0,A2,.0053,True).std();S=r100.make(D);cs=1/sd(S['old']);c=(1/sd(U['old']),1/sd(V['old']));z={k:W[k]+cs*S[k] for k in D};s=sd(z['old'])*252**.5
f=lambda z:dict(到達=int(z[0]),失格=int(z[1]),七=int(z[2]),最悪日=round(z[3],2),最低=round(z[4],2),含み損=round(z[5],2),売買=int(z[6]))
def show(F,ms,w,st,a,b,nm):
    for v in(16.,18.,20.):
        for ad in(0.,2.): q,y=r59.play(F,ms,w,st,dff,a,b,ad,v);print(nm,'揺れ',v,'上乗せ',ad,f(q),'損益%',round(float(y.sum()),2),'月ごと',y.groupby(y.index.to_period('M')).sum().round(1).astype(str).tolist() if v==18 and ad==0 else '',flush=True)
F,ms,_,st=r60.load('22') if hasattr(r60,'load') else __import__('r61').load('22');assert (ms==D['22']['ms']).all()
i=(ms>=pd.Timestamp('2021-10-01').value//10**6)&(ms<pd.Timestamp('2023-01-01').value//10**6);print('2021-10〜2022-12 欠け',F.loc[i,['bo','bh','bl','bc']].isna().sum().sum());show(F,ms,z['22']/s,st,'2021-10-01','2023-01-01','2021-10〜2022-12')
F0=pd.concat(list(map(g.scan,g.FILES)));X=r59.bars('26');F=pd.concat([F0,X[X.k>F0.k.max()]]).sort_values('k').reset_index(drop=True);F,ms,a,b,st,Z=g.build(False,F,sorted(glob.glob(g.R+'fx/usdjpy_*.csv'))+[r59.N_+'j26.csv'] if r59.N_.endswith('new/') else sorted(glob.glob(g.R+'fx/usdjpy_*.csv'))+[g.R+'new/j26.csv'])
O=D['now'];n=len(O['ms']);assert (ms[:n]==O['ms']).all();mo=np.r_[O['O'],((F.bo+F.ao)/2).values[n:].astype(float)];assert np.isfinite(mo).all()
q=g.ny(ms);d=dict(ms=ms,st=st,N=r60.width(F),O=mo,C=F.mc.values.astype(float),k=q.hour.values*2+q.minute.values//30);d['j']=np.flatnonzero(np.r_[(ms[1:]//1800000)!=(ms[:-1]//1800000),False])
_,A,t1,_=r65.picks();del A;r65.load=lambda w:(F,ms,None,st);r63.opens=lambda w,F:(mo,None);u=r65.clock('now',t1);v=r76.series(d,(0.,.5,1));D2=dict(D);D2['now']=d;S2=r100.make(D2)['now']
w=(c[0]*u+c[1]*v+cs*S2)/s;print('11月までの持ち高の差の最大(比)',float(np.abs(w[:n-300]-z['now'][:n-300]/s).max()/np.abs(w).max()),'最後の足',ms[-1],pd.to_datetime(ms[-1],unit='ms'));F['bh']=F.bh.fillna(F.mh);j=np.arange(len(ms))>=n;G=F[j].reset_index(drop=True)
show(G,ms[j],w[j],st[j],'2026-12-02','2026-12-29 22:00','2026-12');print('終了')
