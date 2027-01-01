"""130巡目: 清算値と値決めの前後。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,cells,ext124 as E
from score import Box
A=(('清算値','America/New_York',810),('株の引け','America/New_York',960),('午前の値決め','Europe/London',630),('午後の値決め','Europe/London',900));H=(('前の30分',0),('後の30分',1),('後の2時間',4),('後の6時間',12))
def pos(B,sh=0):
    """節目 t の持ち高は t〜t+1。値段 x[t] は t で終わった30分の終値。次の節目がちょうど30分後でない時は、その時点で持ち高を切る"""
    u=pd.DatetimeIndex(pd.to_datetime(B.ms,unit='ms',utc=True));x=B.x.astype(float);n=np.where(B.N>0,B.N,np.nan);T=len(x);o=[]
    for _,z,m in A:
        q=u.tz_convert(z);mi=(q.hour*60+q.minute).values//30;at=np.flatnonzero(mi==(m//30+sh)%48)                  # 節目がその時刻そのもの
        p=np.r_[-1,at[:-1]];k=(p>=0)&(at>0);k[k]&=(B.b[p[k]]==B.b[at[k]])&(B.ms[at[k]]-B.ms[at[k]-1]==1800000)&(B.ms[at[k]]-B.ms[p[k]]<=4*86400000);a,p=at[k],p[k]
        w=np.zeros(T);w[a-1]=np.nan_to_num(((x[a-1]-x[p])/n[a-1]).clip(-1,1));o.append(w)
        v=np.nan_to_num(((x[a]-x[a-1])/(n[a]*46**-.5)).clip(-1,1))
        for _,h in H[1:]:
            w=np.zeros(T);ok=np.ones(len(a),bool)
            for j in range(h): i=np.minimum(a+j,T-1);ok&=(B.ms[i]-B.ms[a]==j*1800000)&(B.b[i]==B.b[a]);w[i[ok]]=v[ok]
            o.append(w)
    return np.array(o)/np.where(B.N>0,B.N,1)*(B.N>0)
def pnl(B,W):
    G=[];K=[]
    for w in W: a=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,E.C,a,k);G.append(a);K.append(k)
    return np.array(G),np.array(K)
def core(B,G,W,a,cnt):
    X=G.copy();D=[np.flatnonzero(B.wk&(B.db==i)) for i in range(3)]
    for j in range(len(G)):
        e=np.bincount(B.di,W[j]*B.N,minlength=B.nd)/cnt
        for d in D: X[j,d]-=e[d]*a[d].mean()
    return E.stat(X,D)[0]
def rows(B,S):
    W=pos(B)
    class V: pass
    f=0
    for c in(20011,60013,len(B.x)-777):
        b=V();b.ms,b.x,b.N,b.b=B.ms[:c],B.x[:c],B.N[:c],B.b[:c];f+=int((~np.isclose(pos(b)[:,:c-13],W[:,:c-13],atol=1e-12)).sum())
    G,K=pnl(B,W);D=[B.wk&(B.db==i) for i in range(3)];print('先読みの食い違い',f,'建てた回数(16形・3期間)',[[int(((w!=0)&(np.r_[0,w[:-1]]==0)&(B.b==q)).sum()) for q in range(3)] for w in W[:4]]);print('費用の年率シャープ',np.array([np.mean([K[j][d].mean()/G[j][d].std()*252**.5 for d in D]) for j in range(16)]).round(2));print('買いの割合',((W>0).sum(1)/(W!=0).sum(1)).round(2))
    L=np.where(B.N>0,1/np.where(B.N>0,B.N,1),0.);a=np.zeros(B.nd);cells.parts(L,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,0.,a,np.zeros(B.nd));cnt=np.bincount(B.di,minlength=B.nd);t=core(B,G,W,a,cnt);u=[]
    for s in range(1,48):
        w=pos(B,s);g,_=pnl(B,w);u.append(core(B,g,w,a,cnt))
    u=np.array(u);u=u[np.isfinite(u)];print('時刻をずらした',len(u),'通り: 本物',round(t,3),'中央',np.median(u).round(3),'95%点',np.percentile(u,95).round(3),'位置%',round((u<t).mean()*100,1));return G,K,W
if __name__=='__main__': E.rows=rows;E.run({(a[0],h[0]):0 for a in A for h in H})
