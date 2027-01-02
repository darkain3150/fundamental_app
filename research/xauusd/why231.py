"""231巡目: 3版の負けた月の分解。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,base,r59,r100,acct203 as C
from r64 import pnl
dff,D,U,V,_=base.get();S=r100.make(D);sd=lambda w:pnl(D['old'],w,dff,base.A0,base.A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']),1/sd(S['old']));s=sd(c[0]*U['old']+c[1]*V['old']+c[2]*S['old'])*252**.5
W0=np.load(C.F(0))['w'];a2=np.load(C.F(1))['w'];W2=np.load(C.F(2))['w'];i=W2!=0;k=float(np.median((W0+a2/2)[i]/W2[i]));w3=np.load(C.W+'s229/28.npz')['w'];g=1.2451470946662493/k
w3f=(W2-c[0]*U['now']/s/k);j=np.abs(w3)>1e-9*np.abs(w3).max();g=float(np.median(w3[j]/w3f[j]))/k
P={'流れ':c[1]*V['now']/s*g,'傾き':c[2]*S['now']/s*g,'案2':a2/2*g};print('和と3版の差(比)',float(np.abs(sum(P.values())-w3).max()/np.abs(w3).max()))
d=D['now'];z=dff*0;a,b='2023-01-31','2026-12-01';M=lambda y:y.groupby(y.index.to_period('M')).sum()*18
R={}
for n,w in {**P,'全体':w3}.items():
    g0=pnl(d,w,z,a,b,0.,True);f=pnl(d,w,dff,a,b,0.,True);y=pnl(d,w,dff,a,b,.0086,True);R[n]=pd.DataFrame({'値動き':M(g0),'金利':M(f-g0),'費用':M(y-f),'計':M(y)})
    for q,sg in(('買い',1),('売り',-1)): R[n][q]=M(pnl(d,np.where(w*sg>0,w,0),z,a,b,0.,True))
T=R['全体'];neg=T['計']<0;print('負けた月',int(neg.sum()),'/',len(T),'うち費用と金利の前でも負け',int((T['値動き'][neg]<0).sum()),'まとめの節約(合計%)',round(float(T['費用'].sum()-sum(R[n]['費用'].sum() for n in P)),1))
for n in R: print(n,'| 全部',R[n].sum().round(1).to_dict(),'| 負けた月',R[n][neg].sum().round(1).to_dict(),'| その月に負けた割合',round(float((R[n]['計'][neg]<0).mean()),2))
t=pd.to_datetime(d['ms'],unit='ms');i=(t>=a)&(t<b);o=pd.Series(d['O'][i],index=t[i]);N=pd.Series(d['N'][i],index=t[i]);dd=o.groupby(o.index.normalize()).first();dd=dd[dd.index.dayofweek<5];m=dd.index.to_period('M');mv=o.groupby(o.index.to_period('M')).last()-o.groupby(o.index.to_period('M')).first();n_=N.groupby(N.index.to_period('M')).mean()
X=pd.DataFrame({'進んだ幅':mv.abs()/n_,'まっすぐさ':mv.abs()/dd.diff().abs().groupby(m).sum(),'荒さ':n_/o.groupby(o.index.to_period('M')).mean()}).reindex(T.index);print('月',len(T),'上げた月',int((mv.reindex(T.index)>0).sum()),'上げた月の損益',round(float(T['計'][mv.reindex(T.index)>0].sum()),1),'下げた月の損益',round(float(T['計'][mv.reindex(T.index)<=0].sum()),1),'下げた月の数で負け',int((neg&(mv.reindex(T.index)<=0)).sum()))
for x in X: 
    q=pd.qcut(X[x],3,labels=['小','中','大'])
    print(x,{l:(round(float(T['計'][q==l].mean()),2),int(neg[q==l].sum()),int((q==l).sum()),[round(float(R[n]['計'][q==l].mean()),2) for n in P]) for l in('小','中','大')},'(平均%/負けた月/月数/流れ・傾き・案2)')
print('年',{int(y):[round(float(R[n]['計'][T.index.year==y].sum()),1) for n in(*P,'全体')]+[int(neg[T.index.year==y].sum()),round(float(X['まっすぐさ'][T.index.year==y].mean()),2)] for y in range(2023,2027)},'(流れ・傾き・案2・全体・負けた月・まっすぐさ)')
L=pd.Series(neg.values).groupby((~neg.values).cumsum()).sum();print('最長の連続',int(L.max()));print('悪い6か月',[(str(p),round(float(T['計'][p]),1),[round(float(R[n]['計'][p]),1) for n in P],round(float(X['まっすぐさ'][p]),2)) for p in T['計'].nsmallest(6).index])
