"""16巡目: キルゾーンの高安の掃き。決めごとは TICK_RESULTS.md。使い方: r16.py"""
import os,sys,numpy as np,pandas as pd,tk,r7
from concurrent.futures import ProcessPoolExecutor
D_=r7.D;Z=((3,7),(9,12),(14,17));TF=(5,15,30,60);DAY=86400000;WK=tk.weeks('2023-01-01','2027-01-01')
def bars(f):
    t,a,b,_,_=tk.load(f);g=t//300000;i=np.where(np.diff(g,prepend=-1))[0];return pd.DataFrame(dict(ts=g[i]*300000,o=b[i],h=np.maximum.reduceat(b,i),l=np.minimum.reduceat(b,i),c=b[np.append(i[1:],len(b))-1]))
def signals(B):
    n=pd.to_datetime(B.ts,unit='ms',utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)+pd.Timedelta('7h');B=B.assign(sv=n);O=[]
    for tf in TF:
        k=B.sv.dt.floor(f'{tf}min');b=B.groupby(k.values).agg(ts=('ts','min'),h=('h','max'),l=('l','min'),c=('c','last'));x=pd.DatetimeIndex(b.index);end=(x+pd.Timedelta(minutes=tf)).tz_localize(None);off=B.groupby(k.values).apply(lambda g:g.ts.iloc[0]-g.sv.iloc[0].value//1000000 if g.sv.iloc[0].unit=='ns' else g.ts.iloc[0]-int(pd.Timestamp(g.sv.iloc[0]).timestamp()*1000)).values
        T=np.array([int(e.timestamp()*1000) for e in end])+off;hr=x.hour.values;dy=x.normalize();zi=np.full(len(b),-1)
        for j,(p,q) in enumerate(Z): zi[(hr>=p)&(hr<q)]=j
        h,l,c=b.h.values,b.l.values,b.c.values;key=pd.Series(zi).where(zi>=0).values;W=[]
        s=0
        while s<len(b):
            if zi[s]<0: s+=1;continue
            e=s
            while e+1<len(b) and zi[e+1]==zi[s] and dy[e+1]==dy[s]: e+=1
            W.append((s,e));s=e+1
        for (s,e),(s2,e2) in zip(W,W[1:]):
            hi,lo=h[s:e+1].max(),l[s:e+1].min()
            for way,st in((1,s2),(2,e+1)):
                for d in(-1,1):
                    for i in range(st,e2+1):
                        if (c[i]>hi if d<0 else c[i]<lo): break   # 先に外で確定
                        if (h[i]>hi if d<0 else l[i]<lo):
                            if (c[i]<hi if d<0 else c[i]>lo): O.append((tf,way,d,T[i],h[e+1:i+1].max() if d<0 else l[e+1:i+1].min(),hi,lo,T[e2],zi[s]))
                            break
    return pd.DataFrame(O,columns='tf way d T ext hi lo wend z'.split())
def orders(S,x):
    """終わり方ごとの (損切り幅, 利確幅, 期限)。幅は合図の足の後の気配(Bid)からではなく、約定の値から week() で決める。"""
def week(f):
    t,a,b,_,_=tk.load(f);S=pd.read_parquet(D_+'r16sig.pq');o=[];wd=pd.to_datetime(S['T'],unit='ms').dt.weekday.values
    for k in range(0,41):
        # k 平日ぶん後ろへ
        off=np.array([k+2*((w+k)//5) for w in np.minimum(wd,4)]);T=S['T'].values+off*DAY;m=(T>=t[0])&(T<=t[-1]);s=S[m];T=T[m]
        if not len(s): continue
        j0=np.minimum(np.searchsorted(t,s['T'].values),len(t)-1) if k==0 else None
        ref=s.c0.values;rs=np.where(s.d<0,s.ext-ref,ref-s.ext)  # Bidどうしの幅
        for dl in((300,1000) if k==0 else (300,)):
            for ex in(1,2,3):
                tgt=(s.lo if ex==1 else (s.hi+s.lo)/2).values*1.;aim=np.where(s.d<0,ref-tgt,tgt-ref);P=np.zeros(len(s)) if ex==3 else aim-400.;X=np.where(ex==3,s.wend-s['T'],10**12).astype(float)
                if ex==1: aim=np.where(s.d<0,ref-s.lo,s.hi-ref);P=aim-400.
                ok=(~tk.stops(T))&((P>0)|(ex==3))&(X>0);I=np.where(ok)[0]
                if not len(I): continue
                q=tk.run(t,a,b,T[I],s.d.values[I].astype(float),rs[I]+400.,P[I],X[I],dl,tk.HOLD,tk.SP,tk.SL,False,False)
                z=pd.DataFrame(q,columns='ti to q r mae d i S'.split());z['i']=s.index.values[I][z.i.astype(int)];z['k']=k;z['ex']=ex;z['dl']=dl;z['out']=len(I)-len(q);o.append(z)
    return pd.concat(o) if o else None
def count(f):
    t=tk.load(f)[0];return t[0],t[-1]
if __name__=='__main__':
    with ProcessPoolExecutor(4) as P:
        if not os.path.exists(D_+'r16bars.pq'): pd.concat(P.map(bars,WK,chunksize=4)).groupby('ts',as_index=False).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last')).to_parquet(D_+'r16bars.pq')
        B=pd.read_parquet(D_+'r16bars.pq');S=signals(B);S['c0']=B.c.values[np.searchsorted(B.ts.values,S['T'].values)-1];assert (np.where(S.d<0,S.ext>S.c0,S.ext<S.c0)).all();S.to_parquet(D_+'r16sig.pq');print('合図',S.groupby(['tf','way','d']).size().unstack().to_string())
        R=pd.concat(P.map(week,WK,chunksize=4));R=R.reset_index(drop=True);R=R.join(S[['tf','way','z','T']],on='i');R.to_parquet(D_+'r16.pq')
