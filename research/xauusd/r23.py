"""23巡目: 同じ抜けを、約定の仕方だけ変えて測る。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r7,r9,tk,port9,r15
from numba import njit
from concurrent.futures import ProcessPoolExecutor
B=pd.read_parquet(r7.D+'r16bars.pq');O,H,L,C=[B[k].values.astype(float) for k in 'ohlc'];TS=B.ts.values;TE=TS+300000;NS=(48,96,240,480,960)
ny=pd.to_datetime(TS,unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None);SD=(ny+pd.Timedelta('6h')).normalize()   # 18時始まりの取引日
NN=r9.N.shift().reindex(SD).ffill().values if hasattr(r9.N,'reindex') else None
ST=tk.stops(TS);UD=pd.to_datetime(TS//86400000,unit='D')
@njit
def sim(O,H,L,C,half,hh,ll,st,mode,cost):
    """half: その足の終わりが30分の節目か。hh/ll: その足の始まりまでに決まっている過去の高安。戻り: 足ごとの損益(持ち高1)"""
    n=len(C);r=np.zeros(n);pos=0.;pend=0.;armed=0.;lv=0.;left=0;cnt=0
    for i in range(1,n):
        h,l=hh[i],ll[i]
        if not(h>0 and l>0): 
            r[i]=pos*(C[i]-C[i-1]);continue
        m=(h+l)/2;base=C[i-1];g=0.
        if mode!=3 and pend!=9.:                      # 前の足で決めた向きへ、始値で
            w=pend;pend=9.
            if w!=pos and (w==0 or not st[i]): g+=pos*(O[i]-base)-cost*abs(w-pos);pos=w;base=O[i]
            elif w!=pos and st[i] and pos!=0: g+=pos*(O[i]-base)-cost;pos=0.;base=O[i]
        if mode==4 and armed!=0:                      # 抜けた値での指値
            left-=1
            if pos==0 and not st[i] and (L[i]<=lv-150 if armed>0 else H[i]>=lv+150):
                pos=armed;f=min(O[i],lv) if armed>0 else max(O[i],lv);g-=cost;base=f;armed=0.
            elif left<=0: armed=0.
        if mode==3:
            if pos!=0 and (L[i]<m if pos>0 else H[i]>m):
                f=min(O[i],m) if pos>0 else max(O[i],m);g+=pos*(f-base)-cost;pos=0.;base=f
            if pos==0 and not st[i] and (H[i]>h or L[i]<l):
                s=1. if H[i]>h and (L[i]>=l or O[i]-l>h-O[i]) else -1.;f=max(O[i],h) if s>0 else min(O[i],l);g-=cost;pos=s;base=f
                if (L[i]<m if s>0 else H[i]>m): g+=pos*(m-base)-cost;pos=0.;base=m
        r[i]=g+pos*(C[i]-base)
        if mode==3 or (mode!=2 and not half[i]): continue
        p=C[i];w=pos
        if pos!=0 and pos*(p-m)<0: w=0.
        s=1. if p>h else(-1. if p<l else 0.)
        cnt=cnt+1 if s!=0 else 0
        if s!=0 and s!=pos:
            if mode==4: 
                if pos!=0: w=0.
                if armed!=s: armed=s;lv=h if s>0 else l;left=24
            elif mode!=5 or cnt>=2: w=s
        if w!=pos: pend=w
    return r
def levels(n):
    """30分の節目の終値の、過去n個の高安。節目の足の判定には、その節目を含まない値を使う。"""
    e=TE%1800000==0;q=pd.Series(C[e]);h=q.rolling(n,min_periods=int(n*.8)).max().shift();l=q.rolling(n,min_periods=int(n*.8)).min().shift();j=np.searchsorted(TE[e],TE,side='left');j=np.minimum(j,e.sum()-1);return h.values[j],l.values[j],e
def run(x):
    mode,cost=x;R=0
    for n in NS: h,l,e=levels(n);R=R+sim(O,H,L,C,e,np.nan_to_num(h),np.nan_to_num(l),ST,mode,cost)/NN/len(NS)
    y=pd.Series(np.where(np.isfinite(R),R,0)).groupby(UD).sum()[:'2026-11-30'];return y[y.index.weekday<5]
if __name__=='__main__':
    J=[(1,0.),(1,200.),(2,200.),(3,200.),(4,200.),(5,200.)];nm=['①費用0','①元','②5分ごと','③逆指値','④待ち指値','⑤2回確認'];X=[]
    with ProcessPoolExecutor(4) as P: X=list(P.map(run,J))
    for k,y in zip(nm,X): print(k,{s:round(float(port9.sh(y[q:v])),2) for s,(q,v) in port9.SEG.items()})
    print('日ごとの相関(①との)',[round(X[1].corr(y),2) for y in X])
