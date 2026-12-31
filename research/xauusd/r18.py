"""18巡目: 暦と行事で決まる資金の動き。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r9,events
from concurrent.futures import ProcessPoolExecutor
M=r9.M;p=M.p.values;D=pd.DatetimeIndex(M.day);HM=M.hm.values
sv=(pd.to_datetime(M.ts,unit='ms',utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)+pd.Timedelta('7h')).values.astype('datetime64[m]')
days=pd.DatetimeIndex(np.unique(D[D.weekday<5]));DAYS=pd.Series(range(len(days)),days)
ym=days.year*12+days.month;pos=pd.Series(1,days).groupby(ym).cumsum().values;rem=pd.Series(1,days).groupby(ym).transform('size').values-pos   # 月の最初から何日目(1〜)、月末まであと何日(0〜)
# 月末まであと何日 は暦で前もって分かる。取引所の休みで1日ずれる月はそのまま
def at(cond): s=pd.Series(cond,days);return s.reindex(D).fillna(False).astype(bool).values
def rules():
    late=(HM>=1830)|(HM<1630)   # 引けの節目(16:30)で閉じ、18:30に建てる
    act=np.isin(days.month,(1,3,5,7,11))
    yield '月の変わり目の買い','最後の1日と最初の3日',np.where(at((rem==0)|(pos<=3)),1,0)
    yield '限月の乗り換えの売り','受け渡し前の4〜1営業日',np.where(at(act&(rem>=1)&(rem<=4)),-1,0)
    yield '週末前の備えの買い','金曜の欧米',np.where((D.weekday==4)&(HM>=300)&(HM<1630),1,0)
    yield '週明けの備え外しの売り','月曜のアジア',np.where((D.weekday==0)&((HM>=1830)|(HM<300)),-1,0)
    E=events.events();t=pd.DatetimeIndex(E.t);nm=[c for c in E.columns if c!='t'][0];F=t[E[nm].astype(str).str.contains('FOMC').values].values.astype('datetime64[m]')
    a=np.zeros(len(p));b=np.zeros(len(p));h=np.timedelta64(1,'h')
    for x in F:
        a[(sv>=x-24*h)&(sv<x-h)]=1
        i=np.searchsorted(sv,x);j=np.searchsorted(sv,x+h)
        if 0<i<j<len(p) and sv[i-1]>=x-2*h: b[(sv>=x+h)&(sv<x+24*h)]=np.sign(p[j]-p[i-1])
    yield 'FOMC前の買い','24時間前〜1時間前',a
    yield 'FOMC後の続き','1時間後〜24時間後',b
    q=rem==4
    ex=np.zeros(len(days),bool);ex[1:]=q[:-1];k=pd.Series(p).groupby(M.day.values).last().reindex(days);mv=np.sign(k.diff(5)).shift().fillna(0).values;s=pd.Series(np.where(ex,mv,0),days);s=s+s.shift().fillna(0)
    yield 'オプション満期後の動き出し','満期の翌日から2日',s.clip(-1,1).reindex(D).fillna(0).values
if __name__=='__main__':
    import r15,r13
    with ProcessPoolExecutor(4) as P:
        for (k,n,w),(_,_,_,_,r1,_,g,pc) in zip(rules(),P.map(r15.one,rules())): c=r13.pnl(np.asarray(w,float))[2]/2;print(k,n,'回数',round(c),{s:round(float(v),2) for s,v in g.items()},'順位',round(pc*100),'30分遅れ',round(float(r15.sh(r15.day(r1))),2),'★選' if g['選1']>0 and g['選2']>0 and pc>=.95 else '',flush=True)
