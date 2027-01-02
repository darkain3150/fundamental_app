"""236巡目: 部品の採否を過去だけで決めた時の値引き。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,itertools,base,r100,acct203 as C;from r64 import pnl
def fold(y): i=y.index+pd.to_timedelta(np.select([y.index.dayofweek==6,y.index.dayofweek==5],[1,2],0),unit='D');return y.groupby(i).sum()
dff,D,U,V,_=base.get();SL=r100.make(D);sd=lambda w:pnl(D['old'],w,dff,base.A0,base.A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']),1/sd(SL['old']));s=sd(c[0]*U['old']+c[1]*V['old']+c[2]*SL['old'])*252**.5
a=np.load(C.F(1))['w']/2;o=np.load(C.W+'a203_old.npz');a0=pd.Series(o['w1'],index=o['k']).reindex(D['22']['ms']//300000).fillna(0).values/2
def two(x,y): return fold(pd.concat([pnl(D['22'],x,dff,'2021-10-01','2023-01-01',.0086,True),pnl(D['now'],y,dff,'2023-01-01','2026-12-01',.0086,True)]).groupby(level=0).sum())
P=pd.DataFrame({'時刻':two(c[0]*U['22']/s,c[0]*U['now']/s),'流れ':two(c[1]*V['22']/s,c[1]*V['now']/s),'傾き':two(c[2]*SL['22']/s,c[2]*SL['now']/s),'案2':two(a0,a)}).fillna(0);P=P[P.index.dayofweek<5]
K=[list(k) for n in range(1,5) for k in itertools.combinations(P.columns,n)];ir=lambda y:y.mean()/y.std()*252**.5;Q=pd.DataFrame({'+'.join(k):P[k].sum(axis=1) for k in K});v3='流れ+傾き+案2';v4='時刻+流れ+傾き+案2'
print('全体の年率(2023-01〜2026-11)',Q[Q.index>='2023'].apply(ir).round(2).sort_values(ascending=False).head(6).to_dict())
T=pd.date_range('2023-01-01','2026-07-01',freq='6MS');out={k:[] for k in('全部','12か月','3版','4つ','平均')};ch=[]
for t in T:
    te=Q[(Q.index>=t)&(Q.index<t+pd.DateOffset(months=6))]
    for nm,b in(('全部',pd.Timestamp('2021-10-01')),('12か月',t-pd.DateOffset(years=1))):
        tr=Q[(Q.index>=b)&(Q.index<t)];g=tr.apply(ir).idxmax();out[nm].append(te[g]/tr[g].std());ch.append((str(t.date())[:7],nm,g))
        if nm=='全部': out['3版'].append(te[v3]/tr[v3].std());out['4つ'].append(te[v4]/tr[v4].std());out['平均'].append((te/tr.std()).mean(axis=1))
R=pd.DataFrame({k:pd.concat(v) for k,v in out.items()});z=R.apply(ir);print('年率',z.round(2).to_dict(),'3版に対する比',(z/z['3版']).round(2).to_dict());print('年ごと',R.groupby(R.index.year).apply(lambda g:g.apply(ir)).round(2).to_string())
for k in('全部','12か月'): d=R[k]/R[k].std()-R['3版']/R['3版'].std();print(k,'差の÷誤差',round(d.mean()/d.std()*len(d)**.5,2),[g for _,n,g in ch if n==k])
