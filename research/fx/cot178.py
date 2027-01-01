"""178巡目: 投機筋の手じまい(量が毎週公開される注文)。決めごとは ../xauusd/TICK_RESULTS.md。使い方: cot178.py get | run"""
import sys,os,json,urllib.request,urllib.parse,numpy as np,pandas as pd,fx
CODE=dict(金='088691',EUR='099741',JPY='097741',GBP='096742',AUD='232741',CAD='090741',CHF='092741',NZD='112741');P=fx.W+'fxd/cot178.csv';D=pd.Timestamp;NM=['金']+fx.CUR
def get():
    o=[]
    for k,c in CODE.items():
        q=dict([('$select','report_date_as_yyyy_mm_dd as d,noncomm_positions_long_all as l,noncomm_positions_short_all as s,open_interest_all as o'),('$where',f"cftc_contract_market_code='{c}' and d>='2002-01-01' and d<'2025-01-01'"),('$order','d'),('$limit','5000')]);q['$where']=q['$where'].replace('d>=','report_date_as_yyyy_mm_dd>=').replace('d<','report_date_as_yyyy_mm_dd<')
        r=json.load(urllib.request.urlopen('https://publicreporting.cftc.gov/resource/6dca-aqww.json?'+urllib.parse.urlencode(q),timeout=90));x=pd.DataFrame(r);x['k']=k;o.append(x);print(k,len(x),x.d.iloc[0][:10],x.d.iloc[-1][:10],'重複',int(x.d.duplicated().sum()),'最大の間隔(日)',int(pd.to_datetime(x.d).diff().dt.days.max()))
    pd.concat(o).to_csv(P,index=False)
def crowd(k):
    x=pd.read_csv(P);x=x[x.k==k];x=x.assign(d=pd.to_datetime(x.d)).drop_duplicates('d').set_index('d').sort_index();r=(x.l.astype(float)-x.s.astype(float))/x.o.astype(float);c=((r-r.rolling(156,min_periods=104).mean())/r.rolling(156,min_periods=104).std()).clip(-2,2);a=c.index+pd.Timedelta(days=6)
    a=pd.DatetimeIndex([D(2013,11,12) if D(2013,10,1)<=t<=D(2013,10,29) else D(2019,3,12) if D(2018,12,24)<=t<=D(2019,2,26) else u for t,u in zip(c.index,a)]);return c.values,a
def sig(m,c,a,roll=0):
    """日ごと(ロンドン12:00)の目標の大きさ。戻り: 投げの途中、投げの後"""
    c=np.roll(c,roll) if roll else c;q=m.d;i=np.searchsorted(a.values,q.values,'right')-1;old=(q.values-a.values[np.maximum(i,0)])>np.timedelta64(21,'D');g=lambda s:np.where((i-s>=0)&~old,c[np.maximum(i-s,0)],np.nan);n,o=g(0),g(4);d=((m.cl.rolling(65,min_periods=65).mean()-m.cl)/(m.v*65**.5)).values
    adv=lambda z:np.clip(np.nan_to_num(np.sign(z)*d),0,1);s1=np.where(np.abs(n)>=1,-np.sign(n)*np.abs(n)/2*adv(n),0.);e=(np.abs(o)>=1)&(np.sign(o)*(o-n)>=1)&(adv(o)>0);s2=np.zeros(len(q));h=0;v=0
    for t in range(len(q)):
        if h<=0 and e[t]: v=np.sign(o[t]);h=10
        if h>0: s2[t]=v;h-=1
    return np.nan_to_num(s1),s2
def pnl(m,s,step=.25):
    """日ごとの目標から、費用後の日ごとの損益。戻り: 揺れの単位の損益、売買の量"""
    n=len(m.x);p=np.zeros(n);cur=0.;u=0.;t=0;k=np.zeros(n)
    tg=dict(zip(m.i,s));r=np.zeros(n)
    for i in range(n-1):
        if i and m.b[i]!=m.b[i-1]: cur=0.
        if i in tg and m.ok[i] and m.u[i]>0:
            w=tg[i]
            if abs(w-cur)>=step or (w==0 and cur!=0): r[i]-=(abs(w-cur))*m.c[i]/m.u[i] if u==0 else abs(w/m.u[i]-cur/u)*m.c[i];cur=w;u=m.u[i]
        if cur and m.b[i+1]==m.b[i] and np.isfinite(m.x[i+1]-m.x[i]): r[i]+=(cur*(m.x[i+1]-m.x[i])+(cur*m.fl[i] if cur>0 else -cur*m.fs[i]))/u
        k[i]=cur
    return pd.Series(r).groupby(m.day.values).sum(),k
if __name__=='__main__':
    if sys.argv[1]=='get': get();sys.exit()
    import season176 as q
    Ss=[q.Side(s,fx.Box(s)) for s in 'AB'];C={k:crowd(k) for k in NM};yr=252**.5;RO=[k for k in range(-312,313,26) if k]
    sh=lambda y:float(y.mean()/(y.std()+1e-12)*yr)
    def gain(d): return [round(Ss[k].g.gain(d[k].reindex(Ss[k].ud).fillna(0.).values,(Ss[1-k].g.c[Ss[1-k].g.wk].std(),d[1-k].reindex(Ss[1-k].ud).fillna(0.).values[Ss[1-k].g.wk].std())),3) for k in(0,1)]
    from concurrent.futures import ThreadPoolExecutor
    R={}
    def one(a):
        f,j,ro=a;o=[]
        for S in Ss:
            m=S.T[j];s=sig(m,*C[NM[j]],ro)[f];y,_=pnl(m,s);o.append((y[pd.DatetimeIndex(y.index).dayofweek<5],s))
        return o
    import multiprocessing as mp
    jobs=[(f,j,ro) for f in(0,1) for j in range(8) for ro in [0]+RO]
    with mp.get_context('fork').Pool(2) as p: R=dict(zip(jobs,p.map(one,jobs,chunksize=8)))
    J=dict({NM[j]:[j] for j in(0,2,1,4)},主な4市場=[0,2,1,4],通貨7つ=list(range(1,8)),**{'8市場':list(range(8))})
    for f,nm in enumerate(('投げの途中','投げの後')):
        for g,L in J.items():
            pool=lambda ro,k:pd.concat([R[f,j,ro][k][0] for j in L],axis=1).fillna(0.).mean(axis=1)
            d=[pool(0,k) for k in(0,1)];v=[sh(x) for x in d];W=[min(sh(pool(ro,0)),sh(pool(ro,1))) for ro in RO];side=[[round(sh(pnl(Ss[k].T[L[0]],np.where(np.sign(R[f,L[0],0][k][1])==z,R[f,L[0],0][k][1],0))[0]),2) for k in(0,1)] for z in(1,-1)] if len(L)==1 else '' 
            for_=[round(float(np.mean([np.mean(R[f,j,0][k][1]!=0) for j in L])),2) for k in(0,1)];print(nm,g,'年率',np.round(v,2),'持つ日の割合',for_,'相手の中央・90%',np.round(np.quantile(W,[.5,.9]),2),'位置',round(np.mean(np.array(W)<min(v))*100),'差',gain(d),'買いだけ・売りだけ' if side else '',side,'★' if min(v)>0 and np.mean(np.array(W)<min(v))>.9 else '',flush=True)
