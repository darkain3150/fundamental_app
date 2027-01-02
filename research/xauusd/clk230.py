"""230巡目: 時刻の部分を抜いた形と2版の、日ごとの損益の差。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,base,r100,acct203 as C
from r64 import pnl
dff,D,U,V,_=base.get();S=r100.make(D);sd=lambda w:pnl(D['old'],w,dff,base.A0,base.A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']),1/sd(S['old']));s=sd(c[0]*U['old']+c[1]*V['old']+c[2]*S['old'])*252**.5;Q=1.245
W2=np.load(C.F(2))['w'];W0=np.load(C.F(0))['w'];a2=np.load(C.F(1))['w'];i=W2!=0;k=float(np.median(((W0+a2/2)[i]/W2[i])));print('割る数',k,'組の差',float(np.abs((W0+a2/2)/k-W2).max()/np.abs(W2).max()))
w3=np.load(C.W+'s229/28.npz')['w'];w3b=(W2-c[0]*U['now']/s/k);j=np.abs(w3)>1e-9*np.abs(w3).max();print('倍率',float(np.median(w3[j]/w3b[j])))
o=np.load(C.W+'a203_old.npz');ms=D['22']['ms'];z=pd.Series(o['w2'],index=o['k']).reindex(ms//300000);z0=pd.Series(o['w0'],index=o['k']).reindex(ms//300000);r=(ms>=pd.Timestamp('2021-10-01').value//10**6)&(ms<pd.Timestamp('2023-01-01').value//10**6);print('合図のない足',int(z[r].isna().sum()));mine=(c[0]*U['22']+c[1]*V['22']+c[2]*S['22'])/s;print('2021〜22年の候補2の照合 差の最大(比)',float(np.nanmax(np.abs(mine[r]-z0.values[r]))/np.abs(mine[r]).max()),'相関',float(np.corrcoef(mine[r],np.nan_to_num(z0.values[r]))[0,1]))
z=z.fillna(0).values;z3=(z-c[0]*U['22']/s/k)*Q;f=lambda y:f'合計 {y.sum()*18:.1f}% 年率 {y.mean()/y.std()*252**.5:.2f} ÷誤差 {y.mean()/y.std()*len(y)**.5:.2f}'
for nm,cs,sc in(('厳しい(値幅の0.86%)',.0086,True),('指定(片道0.2$)',200.,False)):
    for p,d,x,y,a,b in(('2021-10〜22','22',z,z3,'2021-10-01','2023-01-01'),('2023-01-31〜26-11','now',W2,w3,'2023-01-31','2026-12-01')):
        u,v=pnl(D[d],x,dff,a,b,cs,sc),pnl(D[d],y,dff,a,b,cs,sc);q=u.std()/v.std();v=v*q;e=v-u;print(nm,p,'| 2版',f(u),'| 時刻なし',f(v),'| 差',f(e),'そろえた倍率',round(float(q),3),'| 年ごとの差%',{int(g):round(float(h.sum()*18),1) for g,h in e.groupby(e.index.year)},'月でプラス',round(float((e.groupby(e.index.to_period("M")).sum()>0).mean()),2))
    t=pnl(D['old'],c[0]*U['old'],dff,'2015-04-01','2021-07-01',cs,sc);print('  参考 時刻だけ 2015〜21 年率',round(float(t.mean()/t.std()*252**.5),2))
