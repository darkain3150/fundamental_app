"""9巡目の組: 30分の節目の形を、時価で日ごとの損益(損切り幅あたり)に直し、選ぶ期間だけで選んで組にする。使い方: port9.py [追加の出力名 r10 …]"""
import numpy as np,pandas as pd,r7
M=r7.table();ts=M.ts.values;e=M.e.values;DAY=86400000;dayu=ts//DAY
def daily(z):
    """1日(UTC)ごとの損益R。保有中は節目の値で値洗いし、最後の節目で実際の損益に合わせる。"""
    r=np.zeros(len(M))
    for ti,to,q,d,S in z[['ti','to','q','d','S']].itertuples(index=False,name=None):
        i,x=np.searchsorted(ts,ti),np.searchsorted(ts,to);v=d*(e[i:x+1]-e[i])-200.;v[-1]=q;r[i:x+1]+=np.diff(v,prepend=0.)/S
    return pd.Series(r).groupby(pd.to_datetime(dayu*DAY,unit='ms')).sum()
def load():
    Z=[]
    for f in FS:
        z=pd.read_parquet(r7.D+f+'.pq',filters=[('rep','==',-1)]);z[['ti','to']]=z[['ti','to']].astype(np.int64);Z.append(z)
    return pd.concat(Z)
FS=('r56all','r7','r8','r9')+tuple(a for a in __import__('sys').argv[1:] if a[0]=='r')
sh=lambda x:x.mean()/x.std()*252**.5 if len(x) and x.std()>0 else np.nan
SEG=dict(選1=('2024-07-01','2025-06-30'),選2=('2026-01-01','2026-07-31'),確1=('2025-07-01','2025-12-31'),確2=('2026-08-01','2026-11-30'),最後=('2023-01-01','2024-06-30'),全=('2023-01-01','2026-11-30'))
if __name__=='__main__':
    Z=load();X=pd.DataFrame({k+'・'+u:daily(z) for (k,u),z in Z.groupby(['k','u'],sort=False)}).fillna(0);X=X[X.index.weekday<5][:'2026-11-30'];X.to_parquet(r7.D+'port9.pq')
    T=pd.DataFrame({s:X[a:b].apply(sh) for s,(a,b) in SEG.items()}).round(2);T['件']=[((Z.k+'・'+Z.u)==c).sum() for c in X];print(T.sort_values('全',ascending=False).to_string())
    pick=T.index[(T.選1>0)&(T.選2>0)];print('選ぶ2区間ともプラス',len(pick),list(pick))
    def show(n,c,w): y=X[c]@w;print(n,{s:round(sh(y[a:b]),2) for s,(a,b) in SEG.items()})
    s=pd.concat([X[a:b] for a,b in(SEG['選1'],SEG['選2'])]).std();show('選んだ組(揺れをそろえる)',pick,1/s[pick])
    good=T.index[T.全>0];show(f'後知恵の上限1: 全期間プラスの{len(good)}個を同じ揺れで',good,1/X[good].std())
    C=X[good].cov().values;m=X[good].mean().values
    from scipy.optimize import nnls
    L=np.linalg.cholesky(C);w=nnls(L.T,np.linalg.solve(L,m))[0]
    show('後知恵の上限2: 全期間を見て最もよい配分',good,w)
    # 力がない時: 同じ形の日々の符号の向きを、各形の平均を0にしてから同じ手順で選ぶ
    rng=np.random.default_rng(1);o=[];Y=X-X.mean();mi=(Y.index.year-2023)*12+Y.index.month
    G=[np.where(mi==k)[0] for k in np.unique(mi)]
    for _ in range(300):
        y=Y.iloc[np.concatenate([G[j] for j in rng.integers(0,len(G),len(G))])].values;n=len(y);a,b=y[:n*12//47],y[n*12//47:n*19//47];k=(a.mean(0)>0)&(b.mean(0)>0);c=y[n*19//47:]
        if k.any(): o.append(sh(pd.Series(c[:,k]@(1/np.concatenate([a,b]).std(0)[k]))))
    print('優位性0の時に、選ばなかった期間のシャープの95%点',round(np.quantile(o,.95),2))
