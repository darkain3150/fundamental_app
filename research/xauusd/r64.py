"""64巡目: 流れに乗る形を、2015〜2021年だけで選び直す。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r59,r60,rb_sig as g
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from r61 import load,rates,SEG
from r63 import opens
NS=(24,48,96,192,384,768,1536,2304,3840,5760);IDEA=('抜け','過去と比較','平均と比較');SES=('一日中','夜だけ','昼だけ')
@njit
def state(x,hi,lo):
    o=np.zeros(len(x));s=0.
    for i in range(len(x)):
        if not(hi[i]==hi[i]): s=0.
        else:
            m=(hi[i]+lo[i])/2
            if s>0 and x[i]<m or s<0 and x[i]>m: s=0.
            if x[i]>hi[i]: s=1.
            elif x[i]<lo[i]: s=-1.
        o[i]=s
    return o
def sigs(which):
    F,ms,w,st=load(which);N=r60.width(F);mo,_=opens(which,F);mc=F.mc.values.astype(float);j=np.flatnonzero(np.r_[(F.k.values[1:]//6)!=(F.k.values[:-1]//6),False]);x=pd.Series(mc[j])   # 30分ごとの最後の足
    q=g.ny(ms);mi=q.hour.values*60+q.minute.values;day=(mi>=500)&(mi<810);ix=np.searchsorted(j,np.arange(len(F)),side='left')-1;C={}
    for n in NS:
        p=x.shift();hi,lo=p.rolling(n).max().values,p.rolling(n).min().values
        for a,s in enumerate((state(x.values,hi,lo),np.nan_to_num(np.sign(x-x.shift(n)).values),np.nan_to_num(np.sign(x-x.rolling(n).mean()).values))):
            u=np.where(ix>=0,s[np.maximum(ix,0)],0.)*np.where(N>0,1/np.where(N>0,N,1),0.)
            for z,m in enumerate((np.ones(len(u),bool),~day,day)): C[a,n,z]=np.where(m,u,0.).astype('f4')
    return dict(ms=ms,st=st,N=N,O=mo,C=mc,S=C)
def pnl(D,w,dff,a,b,cost,scaled=False):
    i=(D['ms']>=pd.Timestamp(a).value//10**6)&(D['ms']<pd.Timestamp(b).value//10**6);nt,rt,_=r59.nights(D['ms'][i],dff);O,C=D['O'][i],D['C'][i];fin=np.r_[0,(C*rt)[:-1]]*nt/36500;assert np.isfinite(rt).all()
    return r60.daily(r60.run(w[i].astype(float),O,C,D['st'][i],cost*np.nan_to_num(D['N'][i]) if scaled else np.full(i.sum(),cost),fin),D['ms'][i])
sh=lambda y:float(y.mean()/y.std()*252**.5) if y.std()>0 else np.nan
nm=lambda k:f'{IDEA[k[0]]} {k[1]/46:.1f}日 {SES[k[2]]}'
def rnd(keys): return sh(pnl(B,sum(B['S'][k] for k in keys),dff,'2023-04-01','2026-12-01',200.))
if __name__=='__main__':
    dff=rates();A=sigs('old');s=pd.Series({k:min(sh(pnl(A,w,dff,a,b,.0053,True)) for a,b in(('2015-04-01','2018-07-01'),('2018-07-01','2021-07-01'))) for k,w in A['S'].items()});top=list(s.sort_values(ascending=False).index[:10]);print('90通り 両方プラス',int((s>0).sum()));del A
    B=sigs('now');V=sigs('22');f=lambda D,w,a,b,c=200.:round(sh(pnl(D,w,dff,a,b,c)),2)
    for k in top: print(nm(k),'選ぶ',round(s[k],2),'2023-26',f(B,B['S'][k],'2023-04-01','2026-12-01'),'21-22',f(V,V['S'][k],'2021-10-01','2023-01-01'))
    w=sum(B['S'][k] for k in top);seg={k:f(B,w,'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG};v=f(V,sum(V['S'][k] for k in top),'2021-10-01','2023-01-01')
    al=pd.Series({k:sh(pnl(B,x,dff,'2023-04-01','2026-12-01',200.)) for k,x in B['S'].items()});print('90通りの2023-26の中央',round(al.median(),2),'上位10の中央',round(al[top].median(),2),'以前の順位との順位相関',round(float(s.rank().corr(al.rank())),2));print('考え方ごとの中央',{IDEA[a]:round(al[[k for k in al.index if k[0]==a]].median(),2) for a in range(3)},{SES[z]:round(al[[k for k in al.index if k[2]==z]].median(),2) for z in range(3)})
    rng=np.random.default_rng(64);K=list(s.index)
    with ProcessPoolExecutor(4) as P: z=np.array(list(P.map(rnd,[[K[i] for i in rng.choice(90,10,replace=False)] for _ in range(1000)],chunksize=25)))
    p=(z<seg['全']).mean()*100;print('上位10をまとめた形',seg,'費用0',f(B,w,'2023-04-01','2026-12-01',0.),'21-22',v,'無作為の組 中央',round(float(np.median(z)),2),'順位',round(p,1));print('今の組(同じ計算)',{k:f(B,np.load(g.R+'rb_sig.npz')['w'],'2023-04-01' if k in('最後','全') else a,b) for k,a,b in SEG})
    print('★' if seg['全']>=1 and sum(seg[k]>0 for k in seg if k!='全')>=4 and p>=95 and v>0 else '通過なし');print('終了')
