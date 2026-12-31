"""70巡目: 時刻の形を毎月選び直し、1つの持ち高にまとめる。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,r60,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import load,rates,SEG
from r63 import opens
from r69 import tab,sh
def grid(which,dff):
    F,ms,w,st=load(which);N=r60.width(F);MD,_=opens(which,F);q=g.ny(ms);d=q.normalize();on=q.minute.values%30==0;k=q.hour.values*2+q.minute.values//30;days=pd.date_range(d.min(),d.max(),freq='D');X=pd.DataFrame(dict(d=d[on],k=k[on],o=MD[on],N=N[on]));z=lambda c:X.pivot(index='d',columns='k',values=c).reindex(index=days,columns=range(48));return z('o'),z('N')
def prep():
    global A,G,ACT,COL,GR,P,W,DD,LV,OKD
    dff=rates();o=[];cut={'old':('2015-04-01','2021-06-30'),'22':('2021-07-01','2022-12-31'),'now':('2023-01-01','2026-11-30')}
    for k,(a,b) in cut.items(): t0,t1=tab(k,dff,0.,False)[a:b],tab(k,dff,.0106,False)[a:b];p,n=grid(k,dff);o.append((t0,t1,p[a:b],n[a:b]))
    T0,T1,P_,W_=[pd.concat([x[i] for x in o]).sort_index() for i in range(4)];assert T0.index.is_unique and P_.index.is_unique;COL=list(T1.columns);A=T1.values.astype('f4');ACT=(T0.values-T1.values)>1e-9;DD=T1.index;ix={}
    for i,c in enumerate(COL): ix.setdefault((c[0],c[2]),[]).append(i)
    GR=[np.array(v) for v in ix.values()];G=A.copy()
    for v in GR: G[:,v]-=G[:,v].mean(1,keepdims=True)
    P=P_;W=W_;LV=dff
def choose(m,rng=None):
    a,h,b=m-pd.DateOffset(months=36),m-pd.DateOffset(months=18),m;i1=np.asarray((DD>=a)&(DD<h));i2=np.asarray((DD>=h)&(DD<b));s=np.minimum(sh(G[i1]),sh(G[i2]));s=np.where(ACT[i1|i2].sum(0)>=100,np.nan_to_num(s,nan=-np.inf),-np.inf);top=[]
    for side in(0,1):
        n=0
        for i in np.argsort(-s):
            x=COL[i]
            if s[i]==-np.inf: break
            if x[0]%2==side and all(COL[j][0]!=x[0] or COL[j][2]!=x[2] or min((x[1]-COL[j][1])%48,(COL[j][1]-x[1])%48)>4 for j in top): top.append(i);n+=1
            if n==10: break
    return top
SIZE=None
def play(picks,cost=400.,scaled=False,detail=False):
    """picks: 月→選んだ列。30分の節目に持ち高を並べ、変わった分だけ費用を払う"""
    days=pd.date_range(P.index[0],P.index[-1],freq='D');p=P.reindex(days).values.ravel();w=W.reindex(days).values.ravel();n=len(p);o=np.zeros(n+60);sep=0.
    for m,top in picks.items():
        r=np.flatnonzero((DD>=m)&(DD<m+pd.DateOffset(months=1)));base=(DD[r]-days[0]).days.values*48
        for i in top:
            a,t,h=COL[i];e=base[ACT[r,i]]+t;u=(1. if a%2==0 else -1.)/w[e]/(SIZE or len(top))
            for j in range(h): np.add.at(o,e+j,u)
            sep+=2*np.abs(u).sum()
    o=o[:n];live=np.isfinite(p);q=pd.Series(p).ffill().values;x=np.where(live,o,np.nan);x=pd.Series(x).ffill().fillna(0).values   # 値がない節目では持ち高を変えない
    dp=np.r_[np.diff(q),0.];wd=days.dayofweek.values.repeat(48);nt=np.where(np.arange(n)%48==33,np.where(wd==2,3.,np.where(wd<5,1.,0.)),0.);rt=LV.reindex(days).ffill().values.repeat(48)/36500;dx=np.abs(np.diff(x,prepend=0.));c=(cost*pd.Series(w).ffill().fillna(0).values if scaled else cost)/2
    y=pd.Series(np.nan_to_num(x*dp)-dx*c-np.nan_to_num(np.maximum(x,0)*q*rt*nt),index=days.repeat(48)).groupby(level=0).sum();y=y[y.index.dayofweek<5];return (y,dx.sum(),sep,x) if detail else y
f=lambda y:round(float(sh(y.values)),2)
MS=pd.date_range('2018-04-01','2026-11-01',freq='MS')
def rnd(seed):
    rng=np.random.default_rng(seed);L={(c[0],c[1],c[2]):i for i,c in enumerate(COL)};pk={m:[L[COL[i][0],int(rng.integers(48)),COL[i][2]] for i in top] for m,top in PK.items()};y=play(pk);return f(y['2023-01-31':'2026-11-30'])
if __name__=='__main__':
    prep();dn=DD.to_series().diff().dt.days.max();print('日数',len(DD),'最大の空き',dn,'通り',len(COL),'金利の欠け',int(LV.reindex(DD).isna().sum()));PK={m:choose(m) for m in MS};assert all(len(v)==20 for v in PK.values()),{str(k.date()):len(v) for k,v in PK.items() if len(v)<20}
    y,t1,t0,x=play(PK,detail=True);y0=play(PK,0.);seg={k:f(y[p:str((pd.Timestamp(q)-pd.Timedelta('1D')).date())]) for k,p,q in SEG};v=f(y['2021-10-01':'2022-12-31']);ys=play(PK,.0106,True)
    print('毎月選び直し',seg,'費用0',f(y0['2023-01-31':'2026-11-30']),'21-22',v,'費用0',f(y0['2021-10-01':'2022-12-31']),'2018-04〜2021-09 値幅の費用',f(ys['2018-04-01':'2021-09-30']),'費用0',f(y0['2018-04-01':'2021-09-30']));print('相殺で残った売買の割合',round(t1/t0,2),'年ごと',{int(k):f(u) for k,u in y['2018-04-01':].groupby(y['2018-04-01':].index.year)})
    print('時刻ごとの平均の持ち高(NY、2023年から)',{f'{h:02d}':round(float(np.nanmean((x*pd.Series(W.reindex(pd.date_range(P.index[0],P.index[-1])).values.ravel()).ffill().values).reshape(-1,48)[-1430:,2*h])),2) for h in range(24)},flush=True)
    F,ms,w0,st=load('now');yy=r60.daily(r60.run(w0.astype(float),*[F[c].values.astype(float) for c in('bo','bc')],st,np.full(len(F),200.),np.zeros(len(F))),ms);yy.index=pd.DatetimeIndex(yy.index).tz_localize(None);print('今の組との週の相関',round(float(y['2023-01-31':].resample('W').sum().to_frame('a').join(yy.resample('W').sum().rename('b'),how='inner').corr().iloc[0,1]),2),flush=True)
    with ProcessPoolExecutor(4) as E: z=np.array(list(E.map(rnd,range(int(sys.argv[1]) if len(sys.argv)>1 else 400),chunksize=5)))
    p=float((z<seg['全']).mean()*100);print('時刻を無作為 中央',round(float(np.median(z)),2),'順位',round(p,1));print('★' if seg['全']>=.7 and sum(seg[k]>0 for k in seg if k!='全')>=4 and v>0 and p>=95 else '通過なし');print('終了')
