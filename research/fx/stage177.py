"""177巡目: 期日の注文の先回りと反動。決めごとは ../xauusd/TICK_RESULTS.md。使い方: stage177.py"""
import numpy as np,pandas as pd,fx,season176 as q
D,at_=pd.Timestamp,None
def events(nm,m):
    """176巡目の (建てる日, 閉じる日, 向きの関数) の本番の脚だけ"""
    L=[];add=lambda a,e,f:L.append((a,e,f));d=m.d;n=len(d);gap=np.r_[True,np.diff(d.values).astype('timedelta64[D]').astype(int)<8];B=-10**6
    at=lambda t,side='left':int(d.searchsorted(t,side)) if d[0]<=t<=d[-1]+pd.Timedelta(days=1) and gap[min(d.searchsorted(t),n-1)] else B
    c=lambda s:(lambda k:s);ys=range(2005,2025);me=lambda y,mo:at(D(y,mo,1)+pd.offsets.MonthEnd(0),'right')-1
    if nm=='ディワリ': [add(at(x)-20,at(x-pd.Timedelta(days=2)),c(1)) for x in q.DIW]
    if nm=='旧正月': [add(at(x)-20,at(x)-1,c(1)) for x in q.CNY]
    if nm=='年末の税': [add(me(y,12)-10,None,lambda k:q.z(m,k,240)) for y in ys]
    if nm=='日本の決算': [add(me(y,mo)-10,me(y,mo),c(1)) for y in ys for mo in(3,9)]
    if nm=='四半期末の配分': [add(me(y,mo)-3,None,lambda k:-q.z(m,k,60)) for y in ys for mo in(3,6,9,12)]
    if nm=='商品指数': [add(at(D(y,1,2))+4,at(D(y,1,2))+9,lambda k:-q.z(m,k,250)) for y in ys]
    if nm=='四半期末のドル': [add(me(y,mo)-3,None,c(-1)) for y in ys for mo in(3,6,9,12)]
    if nm=='中国の休み': [add(at(x)-1,at(x+pd.Timedelta(days=6)),c(-1)) for x in q.CNY+[D(y,10,1) for y in ys]]
    return L
N=['ディワリ','旧正月','年末の税','日本の決算','四半期末の配分','商品指数','四半期末のドル','中国の休み'];WHO={'日本の決算':[2],'四半期末のドル':range(1,8)}
def test(Ss,nm,st,sh):
    ev,dy=[],[]
    for S in Ss:
        R={};Y=[];J=WHO.get(nm,[0])
        for j in J:
            m=S.T[j];n=len(m.d)
            for a,e,f in events(nm,m):
                if a<0 or (e is not None and e<0): continue
                if st=='先': x,y_,g=a-10+sh,a+sh,1
                elif e is None: continue
                else: x,y_,g=e+sh,e+10+sh,-1
                if not(0<=x<y_<n): continue
                k=x if st=='先' else a+sh
                if not 0<=k<n: continue
                p=q.pay(m,m.i[x],m.i[y_],g*f(k))
                if p is not None: R.setdefault(m.d[x],[]).append(p.sum());Y.append(p/len(J))
        ev.append(pd.Series({k:np.mean(v) for k,v in R.items()},dtype=float));dy.append((pd.concat(Y).groupby(level=0).sum() if Y else pd.Series(dtype=float)).reindex(S.ud).fillna(0.))
    return ev,dy
if __name__=='__main__':
    Ss=[q.Side(s,fx.Box(s)) for s in 'AB'];SH=[k for k in range(-60,61,5) if k]
    def gain(dy): return [round(Ss[k].g.gain(dy[k].values,(Ss[1-k].g.c[Ss[1-k].g.wk].std(),dy[1-k].values[Ss[1-k].g.wk].std())),3) for k in(0,1)]
    def line(nm,ev,W,dy):
        a=pd.concat(ev);v=[x.mean() for x in ev];t=a.mean()/(a.std(ddof=1)/len(a)**.5);pos=np.mean(np.array(W)<min(v))*100;print(nm,'回数',[len(x) for x in ev],'1回の費用後',np.round(v,3),'平均÷誤差',round(t,2),'位置',round(pos),'差',gain(dy),'★' if min(v)>0 and t>=2 and pos>90 else '',flush=True)
    for st in('先','反'):
        P={sh:[test(Ss,nm,st,sh) for nm in N if st=='先' or nm in('ディワリ','旧正月','日本の決算','商品指数','中国の休み')] for sh in [0]+SH};ns=[n for n in N if st=='先' or n in('ディワリ','旧正月','日本の決算','商品指数','中国の休み')]
        for i,nm in enumerate(ns): line(st+' '+nm,P[0][i][0],[min(x.mean() for x in P[sh][i][0]) for sh in SH],P[0][i][1])
        yr=lambda L:[pd.concat([x[0][k]/max(len(x[0][k]),1)*len(set(x[0][k].index.year)) for x in L]).groupby(lambda d:d.year).sum() for k in(0,1)]
        line(st+' まとめ(年ごとの合計)',yr(P[0]),[min(x.mean() for x in yr(P[sh])) for sh in SH],[sum(x[1][k] for x in P[0]) for k in(0,1)])
