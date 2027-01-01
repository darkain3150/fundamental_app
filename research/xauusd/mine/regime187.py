"""187巡目: 主要7通貨のまっすぐさで、トレンド用とレンジ用を切り替える。決めごとは ../TICK_RESULTS.md。使い方: regime187.py / regime187.py look(先読みの点検)"""
import sys,os,numpy as np,pandas as pd
from numba import njit
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/../../fx'];import zlag186 as z,mtf182 as m
def ny(ms): return (pd.DatetimeIndex(pd.to_datetime(ms,unit='ms',utc=True)).tz_convert('America/New_York')+pd.Timedelta('7h')).tz_localize(None).normalize()
def eff(C): x=np.log(C);return (x-x.shift(20)).abs()/x.diff().abs().rolling(20).sum()
def rank(e):
    """過去250日(その日を含む)の中の順位が真ん中以上か。1/0/欠け"""
    r=e.rolling(250).rank(pct=True);return (r>=.5).astype(float).where(r.notna())
def daily(ms,c): s=pd.Series(c,index=ny(ms)).groupby(level=0).last();return s[s.index.dayofweek<5]
def states(S,d):
    """7組がそろう日だけを使う(1組の休日1日で、順位が250日欠けるのを防ぐ。補わない)"""
    import mtf184 as M
    D=pd.concat([daily(q.ms.values,q.c.values) for q in (M.pair(j,S) for j in range(7))],axis=1,keys=M.fx.PAIR).dropna();return D,daily(d.ms.values,d.c.values)
@njit(cache=True)
def trend(o,h,l,c,ok,halt):
    R=[];op=0;e=0.;ei=0;n=len(c)
    for i in range(20,n-1):
        if op!=0:
            x=l[i-10:i].min() if op==1 else h[i-10:i].max()
            if (c[i]-x)*op<0: R.append((op,ei,i+1,e,o[i+1],1));op=0
        if op==0 and ok[i+1] and not halt[i+1]:
            op=1 if c[i]>h[i-20:i].max() else -1 if c[i]<l[i-20:i].min() else 0
            if op!=0: e=o[i+1];ei=i+1
    if op!=0: R.append((op,ei,n-1,e,c[n-1],4))
    return R
@njit(cache=True)
def rng_(o,h,l,c,mu,sd,ok,halt):
    R=[];op=0;e=0.;ei=0;st=0.;out=0;ex=0.;n=len(c)
    for i in range(20,n-1):
        if op!=0 and i>=ei:
            hit=(o[i]-st)*op<=0 or ((l[i] if op==1 else h[i])-st)*op<=0
            if hit: R.append((op,ei,i,e,o[i] if (o[i]-st)*op<=0 else st,2));op=0
            elif (c[i]-mu[i])*op>=0: R.append((op,ei,i+1,e,o[i+1],3));op=0
        s=1 if c[i]>mu[i]+2*sd[i] else -1 if c[i]<mu[i]-2*sd[i] else 0
        if s!=0:
            v=h[i] if s==1 else l[i];ex=v if out!=s else (max(ex,v) if s==1 else min(ex,v));out=s
        elif out!=0:
            v=max(ex,h[i]) if out==1 else min(ex,l[i])            # 戻った足の髭も「外へ出ていた間」に含める
            if op==0 and ok[i+1] and not halt[i+1] and (mu[i]-c[i])*-out>0 and (o[i+1]-v)*-out>0: op=-out;e=o[i+1];ei=i+1;st=v
            out=0
    if op!=0: R.append((op,ei,n-1,e,c[n-1],4))
    return R
class P:
    def __init__(s,S,d=None,D=None):
        s.z=z.Z(S,240,d);s.S=S;q=s.z;D,G=D or states(S,q.d);s.D=D;s.day=ny(q.ms);s.f=rank(eff(D).mean(axis=1,skipna=False));s.g=rank(eff(G));b=pd.Series(q.p[3]).rolling(20);s.mu,s.sd=b.mean().values,b.std(ddof=0).values
        s.live=(q.ms>=q.lo)&(q.ms<q.hi)&(q.N>0)
    def at(s,f,shift=0):
        """4時間足の始まりの時点で使える状態: 前の日までの終値だけ"""
        v=f.shift(shift).dropna();i=np.searchsorted(v.index.values,s.day.values,'left')-1;a=(s.day.values-v.index.values[np.maximum(i,0)])/np.timedelta64(1,'D');return np.where((i>=0)&(a<=5),v.values[np.maximum(i,0)],np.nan)
    def go(s,tool,ok,side=0):
        q=s.z;ok=ok&s.live;R=trend(*q.p,ok,q.halt) if tool=='t' else rng_(*q.p,s.mu,s.sd,ok,q.halt);y=np.zeros(len(q.ud))
        if side: R=[r for r in R if r[0]==side]
        if not len(R): return y,pd.DataFrame(dict(D=[],E=[],X=[],p=[],w=[],h=[]))
        D,E,X=(np.array([r[i] for r in R],np.int64) for i in range(3));e,x=(np.array([r[i] for r in R]) for i in(3,4));p=z.money(E,X,D,e,x,q.p[3],q.N,q.kc,q.F,q.st,q.di,y);return y,pd.DataFrame(dict(D=D,E=E,X=X,p=p,w=[r[5] for r in R],h=(q.ms[X]-q.ms[E])/3600000))
    def book(s,a,inv=False,side=0):
        T,R=(a==1),(a==0)
        if inv: T,R=R,T
        u,v=s.go('t',T,side),s.go('r',R,side);return u[0]+v[0],pd.concat([u[1],v[1]])
f=lambda v,n=4:[round(float(a),n) for a in v]
if __name__=='__main__':
    if 'look' in ARG:
        d=m.bars('A');a=P('A',d)
        for cut in(250001,400003):
            k=d.iloc[:cut].copy();last=ny(k.ms.values[-1:])[0];D=a.D[a.D.index<last];b=P('A',k,(D,daily(k.ms.values,k.c.values).loc[lambda x:x.index<last]));n=len(b.z.st)-2;x,y=a.at(a.f)[:n],b.at(b.f)[:n];g,h=a.at(a.g)[:n],b.at(b.g)[:n];ne=lambda p,q:int(((p!=q)&~(np.isnan(p)&np.isnan(q))).sum());print(cut,'状態の食い違い',ne(x,y),ne(g,h),end=' ')
            for t in'tr': u,v=[w.go(t,w.at(w.f)==(t=='t'))[1] for w in(a,b)];v=v[v.X<n];u=u[u.X<n];print(t,len(u),len(v),int((u[['D','E','X']].values!=v[['D','E','X']].values).sum()) if len(u)==len(v) else -1,end=' ')
            print()
        sys.exit()
    Q=[P(S) for S in'AB'];G=[q.z.g for q in Q]
    def gain(ys):
        o=[]
        for k in(0,1): w=G[1-k];sd=(w.c[w.wk].std(),ys[1-k][w.wk].std()+1e-12);o.append(round(G[k].gain(ys[k],sd),3))
        return o
    sr=lambda ys:[g.whole(y) for g,y in zip(G,ys)];pf=lambda r:r[r>0].sum()/-r[r<0].sum()
    def show(t,r,extra=''):
        ys=[a[0] for a in r];q=[a[1] for a in r];v=np.concatenate([y[g.wk] for y,g in zip(ys,G)]);print(t,'回数',[len(a) for a in q],'1回(N)',f([a.p.mean() for a in q]),'勝率',f([(a.p>0).mean() for a in q],2),'PF',f([pf(a.p) for a in q],2),'÷誤差',round(float(v.mean()/v.std()*len(v)**.5),2),'年率',f(sr(ys),2),'候補2への差',gain(ys),'保有h中央・最長',[(round(a.h.median()),round(a.h.max())) for a in q],extra,flush=True);return [a.p.mean() for a in q]
    W=[q.at(q.f) for q in Q];V=[q.at(q.g) for q in Q]
    for n,w in(('7通貨',W),('金自身',V)): print(n,'続く時期の割合',f([np.nanmean(a[q.live]) for a,q in zip(w,Q)],2),'入れ替わり/年',f([(np.diff(a[q.live&~np.isnan(a)])!=0).sum()/(q.live.sum()/6/252) for a,q in zip(w,Q)],1),'値なし',[int(np.isnan(a[q.live]).sum()) for a,q in zip(w,Q)])
    print('7通貨と金自身の一致',f([np.nanmean((a==b)[q.live]) for a,b,q in zip(W,V,Q)],2))
    for n,w in(('7通貨',W),('金自身',V)):
        r=[q.book(a) for q,a in zip(Q,w)];B=[sr([q.book(q.at(q.f if n=='7通貨' else q.g,20*k))[0] for q in Q]) for k in range(1,25)];mn=min(sr([a[0] for a in r]))
        show(f'[{n}] 切り替えあり',r,('位置',round(np.mean([min(b)<mn for b in B])*100),'ずらしの中央',f(np.median(B,0),2)));show('  逆',[q.book(a,True) for q,a in zip(Q,w)])
        for s,k in((1,'買い'),(-1,'売り')): show('  '+k,[q.book(a,side=s) for q,a in zip(Q,w)])
        for t,k in(('t','トレンド用'),('r','レンジ用')): a=[show(f'  {k} {("行き来","続く")[i]}の時期',[q.go(t,x==i) for q,x in zip(Q,w)]) for i in(1,0)];print('   切り替えの価値(1回N)',f([(a[0][i]-a[1][i])*(1 if t=='t' else -1) for i in(0,1)]))
    al=[~np.isnan(a) for a in W];show('切り替えなし',[(lambda u,v:(u[0]+v[0],pd.concat([u[1],v[1]])))(q.go('t',a),q.go('r',a)) for q,a in zip(Q,al)])
    for t,k in(('t','トレンド用だけ'),('r','レンジ用だけ')): show(k,[q.go(t,a) for q,a in zip(Q,al)])
