"""87巡目: FOMCから数えた週。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,r60,events as e,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import SEG,rates
from r64 import pnl,sh
from r72 import light
def meets():
    E=e.events();c='n' if 'n' in E.columns else [x for x in E.columns if x!='t'][0];a=pd.DatetimeIndex(E[E[c].astype(str).str.contains('FOMC')].t).normalize();O=r60.ev_old();return a.union(pd.DatetimeIndex(O[O.n=='FOMC'].t).normalize()).unique().sort_values().values.astype('datetime64[D]')
def week(D,M,sh0=None):
    """-1: 奇数の週(売り), 1: 偶数の週(買い), 0: 日程の外。sh0: 会合ごとのずらし"""
    d=(g.ny(D['ms'])+pd.Timedelta('7h')).normalize();d=(d.tz_localize(None) if d.tz is not None else d).values.astype('datetime64[D]');u,iv=np.unique(d,return_inverse=True);i=np.searchsorted(M,u,side='right')-1;c=np.where(i>=0,np.busday_count(M[np.maximum(i,0)],u),-99)
    n=np.minimum(i+1,len(M)-1);b=(i+1<len(M))&(np.busday_count(u,M[n])==1);q=np.where(b,-1,c);k=np.where(b,i+1,i);ok=(k>=0)&(q<=40);o=sh0[np.maximum(k,0)] if sh0 is not None else 0
    return np.where(ok,np.where(((q+1+o)//5)%2==0,1,-1),0)[iv],u,q
size=lambda D,w:np.nan_to_num(w/np.where(D['N']>0,D['N'],np.nan))
f=lambda k,w,a,b,c=200.,s=False:round(sh(pnl(D[k],size(D[k],w),DF,a,b,c,s)),2)
def rnd(i): return f('now',week(D['now'],M,np.random.default_rng(i).integers(0,10,len(M)))[0],'2023-04-01','2026-12-01')
if __name__=='__main__':
    DF=rates();M=meets();print('会合',len(M),'年ごと',pd.Series(M).dt.year.value_counts().sort_index().to_dict());D={k:light(k) for k in('old','22','now')};W={}
    for k in D: W[k],u,q=week(D[k],M);print(k,'会合からの日の最大',int(q.max()),'買いの割合',round(float((W[k]>0).mean()),2),'売り',round(float((W[k]<0).mean()),2))
    for nm,h in(('買いだけ',lambda w:np.maximum(w,0)),('売りだけ',lambda w:np.minimum(w,0)),('買いと売り',lambda w:w)):
        o=[f('old',h(W['old']),a,b,.0053,True) for a,b in(('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01'))];seg={k:f('now',h(W['now']),'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f('22',h(W['22']),'2021-10-01','2023-01-01');print(nm,'以前',o,seg,'費用0',f('now',h(W['now']),'2023-04-01','2026-12-01',0.),'21-22',v,flush=True)
    with ProcessPoolExecutor(4) as E: z=np.array(list(E.map(rnd,range(int(sys.argv[1]) if len(sys.argv)>1 else 1000),chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('ずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(p,1));print('★' if min(o)>0 and seg['全']>=.7 and v>0 and p>=95 and sum(seg[t]>0 for t in seg if t!='全')>=4 else '通過なし');print('終了')
