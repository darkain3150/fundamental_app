"""81巡目: その時刻としては異常に大きい動きの後。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG,rates
from r64 import pnl,sh
from r72 import light
MS=(1,2,8);KS=(3.,5.,8.);HS=(1,4,12,24,48)
def group(D,m):
    """続く側の持ち高(k・hの平均)。戻る側は符号を逆にする"""
    ms,N=D['ms'],np.nan_to_num(D['N']);b=ms//1800000;j=np.flatnonzero(np.r_[b[1:]!=b[:-1],False]);x=pd.Series(D['C'][j]);t=b[j]+1;dt=pd.Series(t).diff(m).values
    v=(x-x.shift(m)).where(dt==m)                      # 休場をまたぐ動きは使わない
    sl=t%48;r=(v.abs()/v.abs().groupby(sl).transform(lambda q:q.rolling(60,min_periods=40).median().shift())).values;s=np.sign(v.values);o=np.zeros(len(ms)+1);cnt=[]
    for k in KS:
        e=np.flatnonzero((np.nan_to_num(r)>=k)&(s!=0)&(D['st'][j+1]==0)&(N[j]>0));cnt.append(len(e))
        for h in HS:
            a=j[e]+1;z=np.searchsorted(ms,ms[a]+h*3600000);q=s[e]/N[j[e]]/15;np.add.at(o,a,q);np.add.at(o,z,-q)
    return np.cumsum(o)[:-1],cnt
f=lambda k,w,a,b,c=200.,s=False:round(sh(pnl(D[k],w,DF,a,b,c,s)),2)
def rnd(L): return f('now',np.r_[np.zeros(L),W0[:-L]],'2023-04-01','2026-12-01')
if __name__=='__main__':
    DF=rates();D={k:light(k) for k in('old','22','now')};R={}
    for m in MS:
        G={k:group(D[k],m) for k in D}
        for nm,s in(('続く',1),('戻る',-1)):
            W={k:s*G[k][0] for k in D};o=[f('old',W['old'],a,b,.0053,True) for a,b in(('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01'))];seg={k:f('now',W['now'],'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f('22',W['22'],'2021-10-01','2023-01-01');R[nm,m]=(o,seg,v,W['now']);print((nm,m),'以前',o,seg,'費用0',f('now',W['now'],'2023-04-01','2026-12-01',0.),'21-22',v,'合図(kごと)',{k:G[k][1] for k in D},flush=True)
    k=max(R,key=lambda k:min(R[k][0]));_,seg,v,W0=R[k];print('選んだ形',k,flush=True);L=np.unique(np.linspace(288,60*276,int(sys.argv[1]) if len(sys.argv)>1 else 2000).astype(int)).tolist()
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(rnd,L,chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('ずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(p,1));print('★' if seg['全']>=.7 and v>0 and p>=95 and sum(seg[q]>0 for q in seg if q!='全')>=4 else '通過なし');print('終了')
