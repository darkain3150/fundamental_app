"""86巡目: 長い流れの中の、短い戻りで流れの向きに建てる。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG,rates
from r64 import pnl,sh
from r72 import light
NL=(768,2304,5760);MS=(8,24,48);KS=(.25,.5,1.);HS=(4,12,24)
def make(D):
    """戻り: 買いの持ち高, 売りの持ち高, 流れだけ, 合図の数(k×m), 閉じ残り"""
    ms,N=D['ms'],np.nan_to_num(D['N']);b=ms//1800000;j=np.flatnonzero(np.r_[b[1:]!=b[:-1],False]);x=pd.Series(D['C'][j]);n=N[j]
    T=sum(np.sign(x-(x.rolling(q).max()+x.rolling(q).min())/2) for q in NL)/len(NL);T=np.nan_to_num(T.values);o=np.zeros((2,len(ms)+1));cnt={}
    for m in MS:
        v=(x-x.shift(m)).values/np.where(n>0,n,np.nan)
        for k in KS:
            c=np.nan_to_num(-v*np.sign(T))>=k;e=np.flatnonzero(c&~np.r_[False,c[:-1]]&(T!=0)&(n>0)&(D['st'][j+1]==0));cnt[m//2,k]=len(e)
            for h in HS:
                a=j[e]+1;z=np.searchsorted(ms,ms[a]+h*3600000);q=T[e]/n[e]/27
                for s,i in((1,0),(-1,1)): g=np.sign(q)==s;np.add.at(o[i],a[g],q[g]);np.add.at(o[i],z[g],-q[g])
    p=np.cumsum(o,1)[:,:-1];ix=np.searchsorted(j,np.arange(len(ms)),side='left')-1;w=np.where(ix>=0,(T/np.where(n>0,n,np.inf))[np.maximum(ix,0)],0.);return p[0],p[1],w,cnt
f=lambda k,w,a,b,c=200.,s=False:round(sh(pnl(D[k],w,DF,a,b,c,s)),2)
def rnd(L): return f('now',np.r_[np.zeros(L),W0[:-L]],'2023-04-01','2026-12-01')
def rep(nm,i):
    W={k:(G[k][0]+G[k][1] if i is None else G[k][i]) for k in D};o=[f('old',W['old'],a,b,.0053,True) for a,b in(('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01'))];seg={k:f('now',W['now'],'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f('22',W['22'],'2021-10-01','2023-01-01');print(nm,'以前',o,seg,'費用0',f('now',W['now'],'2023-04-01','2026-12-01',0.),'21-22',v,flush=True);return o,seg,v,W
if __name__=='__main__':
    DF=rates();D={k:light(k) for k in('old','22','now')};G={k:make(D[k]) for k in D};print('合図',{k:G[k][3] for k in D},'最後の残り',[float(np.abs(G['now'][i][-1])) for i in(0,1)])
    rep('流れだけ',2);rep('買い',0);rep('売り',1);o,seg,v,W=rep('戻りで建てる',None);W0=W['now'];print('持つ時間の割合',round(float((W0!=0).mean()),2))
    z=np.load('/tmp/claude-0/s/775658199698/scratchpad/r77_sig.npz')
    a=[pnl(D['now'],w,DF,'2023-04-01','2026-12-01',200.) for w in(W0,z['w'])];print('77巡目の組との日ごとの相関',round(float(a[0].corr(a[1])),2),'照合',bool((z['ms']==D['now']['ms']).all()),'77の組',round(sh(a[1]),2))
    L=np.unique(np.linspace(288,60*276,int(sys.argv[1]) if len(sys.argv)>1 else 1000).astype(int)).tolist()
    with ProcessPoolExecutor(3) as E: q=np.array(list(E.map(rnd,L,chunksize=10)))
    p=float((q<seg['全']).mean()*100);print('ずらした比較',len(q),'中央',round(float(np.median(q)),2),'順位',round(p,1));print('★' if min(o)>0 and seg['全']>=.7 and v>0 and p>=95 and sum(seg[t]>0 for t in seg if t!='全')>=4 else '通過なし');print('終了')
