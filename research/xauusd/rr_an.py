"""T030 rr_check.py の結果を、年ごとと、損切り幅を1とした単位(R)で見る。15分足の買い・売りは均等に持った口座の判定も。損益は決済した日に付ける(日中・日またぎの含み損は入らない)。"""
import pandas as pd,numpy as np,why
from box import Box
S=why.S
for t in(1,5,15):
    T=pd.read_pickle(S+f'rr{t}.pkl');T['gR']=T.g/T.d;T['nR']=T.net/T.d;T['w']=(T.g>0)*100.
    print('足',t);print(T.groupby(['元','売買','RR','年'],observed=True).agg(回数=('g','size'),勝率=('w','mean'),前=('g','mean'),後=('net','mean'),前R=('gR','mean'),後R=('nR','mean')).round(3).to_string())
    if t==15:
        srv=Box().A.d.srv;ds=pd.DatetimeIndex(sorted(srv.dt.normalize().unique()));T['日']=srv.dt.normalize().values[T.出.astype(int)];U={}
        for (sd,rr),q in T.groupby(['売買','RR'],observed=True):
            s=why.norm_(q.groupby('日').nR.sum().reindex(ds).fillna(0)).loc['2023-07-01':'2025-12-31'];U[f'15分足 {sd} RR{rr}']=s;b=why.brief(s);print(sd,rr,{k:(round(float(v),2) if k=='シャープ' else v) for k,v in b.items()},why.gate(s))
        why.write('rr_check',[why.report(k,s) for k,s in U.items()],' rr_check.py(損切りは仮説の位置、利確は損切り幅のRR倍)を均等に持った口座。')
