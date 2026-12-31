"""74巡目: ほかの市場の流れを金の持ち高の向きに使う。決めごとは TICK_RESULTS.md"""
import os,warnings,glob,numpy as np,pandas as pd,r64,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG,rates
from r64 import pnl,sh,state
from r73 import band
warnings.filterwarnings("ignore",message="Mean of empty slice")
MK=dict(xagusd=1,eurusd=1,audusd=1,usdjpy=-1,ustbondtrusd=1,lightcmdusd=1,usa500idxusd=-1);NS=(24,48,96,192,384,768,1152,1920,2880);A0,A2='2015-04-01','2021-07-01'
def flow(c):
    d=pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f'{g.R}mk/{c}_*.csv')) if os.path.getsize(p)>50]);d.columns=[x.lower() for x in d.columns];d=d.drop_duplicates('timestamp').sort_values('timestamp');n0=len(d)
    d=d[(d.high>d.low)|(d.close!=d.close.shift())].reset_index(drop=True);x=d.close;s=0.;p=x.shift()   # 動きのない足は休場
    for n in NS:
        hi,lo=p.rolling(n).max().values,p.rolling(n).min().values;u=np.nanmean([np.where(np.isfinite(hi),q,np.nan) for q in(state(x.values,hi,lo),np.sign(x-x.shift(n)).values,np.sign(x-x.rolling(n).mean()).values)],0) if n else 0;s=s+u
    y=pd.Series(MK[c]*s/len(NS),index=d.timestamp.values+3600000);q=pd.to_datetime(d.timestamp,unit='ms');print(c,'行',n0,'→',len(d),q.iloc[0],q.iloc[-1],'値',x.iloc[0],x.iloc[-1],'合図の始まり',pd.to_datetime(y.first_valid_index(),unit='ms'),'平均の向き',round(float(y.mean()),2),'最大の空き',q.diff().max(),flush=True);return y.dropna()
def at(y,ms,lag=0):
    if lag: y=pd.Series(y.values[:-lag],index=y.index[lag:])
    i=np.searchsorted(y.index.values,ms,side='right')-1;v=np.where(i>=0,y.values[np.maximum(i,0)],np.nan);old=ms-y.index.values[np.maximum(i,0)]>48*3600000;m=pd.DatetimeIndex(pd.to_datetime(ms,unit='ms')).dayofweek.values;return np.where(old&(m>0)&(m<6),np.nan,v)   # 日・月曜は週末の分を許す
def mean(Y,ms,lag=0):
    X=np.array([at(y,ms,lag) for y in Y]);k=np.isfinite(X).sum(0);return np.where(k>0,np.nansum(X,0)/np.maximum(k,1),0.),k
def tgt(u,D): return np.nan_to_num(u)*np.where(D['N']>0,1/np.where(D['N']>0,D['N'],1),0.)
f=lambda D,w,a,b,c=200.,s=False:round(sh(pnl(D,w,DF,a,b,c,s)),2)
def rep(D,W,first='2023-04-01'): return f(D['old'],W['old'],A0,A2,.0053,True),{k:f(D['now'],W['now'],first if k in('最後','全') else a,b) for k,a,b in SEG},f(D['now'],W['now'],first,'2026-12-01',0.),f(D['22'],W['22'],'2021-10-01','2023-01-01')
def banded(D,U):
    q=D['old'];j=(q['ms']>=pd.Timestamp(A0).value//10**6)&(q['ms']<pd.Timestamp(A2).value//10**6)&(q['N']>0);m=.25*float(np.abs(U['old'][j]).mean());return {k:band(tgt(U[k],D[k]),D[k]['N'],D[k]['st'],m) for k in D}
def lagjob(L):
    u,_=mean(Y,DD['now']['ms'],L);return f(DD['now'],band(tgt(u,DD['now']),DD['now']['N'],DD['now']['st'],MM),'2023-04-01','2026-12-01')
if __name__=='__main__':
    DF=rates();D={};G={}
    for wh in('old','22','now'): d=r64.sigs(wh);D[wh]={k:x for k,x in d.items() if k!='S'};G[wh]=sum(d['S'].values())/90*np.nan_to_num(d['N'])
    Y={c:flow(c) for c in MK};pr=lambda nm,r:print(nm,'以前',r[0],r[1],'費用0',r[2],'21-22',r[3],flush=True)
    WG=banded(D,G);rg=rep(D,WG);pr('②金の流れ(幅0.25)',rg);y=lambda wh,w,a,b:pnl(D[wh],w,DF,a,b,200.);yg=y('now',WG['now'],'2023-04-01','2026-12-01')
    for c in MK: U={k:np.nan_to_num(at(Y[c],D[k]['ms'])) for k in D};W=banded(D,U);pr(' ⓐ'+c,rep(D,W));print('    金との相関',round(float(yg.corr(y('now',W['now'],'2023-04-01','2026-12-01'))),2))
    Y=list(Y.values());M={k:mean(Y,D[k]['ms']) for k in D};print('合図のある市場の数',{k:dict(zip(*np.unique(v[1],return_counts=True))) for k,v in M.items()});U={k:v[0] for k,v in M.items()};W=banded(D,U);rb=rep(D,W);pr('ⓑ7つの平均',rb);print('  金との相関',round(float(yg.corr(y('now',W['now'],'2023-04-01','2026-12-01'))),2))
    s=[pnl(D['old'],x['old'],DF,A0,A2,.0053,True).std() for x in(WG,W)];WC={k:WG[k]/s[0]+W[k]/s[1] for k in D};rc=rep(D,WC);pr('ⓒ組',rc)
    q=D['old'];j=(q['ms']>=pd.Timestamp(A0).value//10**6)&(q['ms']<pd.Timestamp(A2).value//10**6)&(q['N']>0);MM=.25*float(np.abs(U['old'][j]).mean());DD=D
    with ProcessPoolExecutor(4) as E: z=np.array(list(E.map(lagjob,range(20,501,8))))
    print('ⓑ合図をずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(float((z<rb[1]['全']).mean()*100),1));n=lambda r:sum(r[1][k]>0 for k in r[1] if k!='全')>=4
    print('部品として残す',rb[1]['全']>=.7 and n(rb) and rb[3]>0);print('★' if rc[0]>rg[0] and rc[3]>rg[3] and rc[1]['全']>rg[1]['全'] and rc[1]['全']>=2 and n(rc) else '通過なし');print('終了')
