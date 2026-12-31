"""T013 GVZ: 値幅の見込みと、当日の流れの確度調整。FREDの値を2営業日後の朝から使う。欠損は埋めない。"""
from eng import *
A=Data('2025-12-31 23:59');D=A.D;Q=pd.read_pickle(S+'streams2.pkl');days=D.index[(D.index>='2023-01-20')]
g=pd.read_csv(S+'gvz_t.csv',index_col=0,parse_dates=True).iloc[:,0];g=pd.to_numeric(g,errors='coerce').dropna()
u=pd.Series(g.values,g.index+pd.offsets.BDay(2));u=u[~u.index.duplicated(keep='last')];v=u.reindex(days,method='ffill',tolerance=pd.Timedelta('4D'))
print('GVZ',len(g),g.index[0].date(),g.index[-1].date(),'使えない日',int(v.isna().sum()),'/',len(days))
rg=((D.h-D.l)/D.c.shift()*100);a20=rg.rolling(20).mean().shift().reindex(days);a5=rg.rolling(5).mean().shift().reindex(days);imp=v/252**.5
X={'水準':v,'実際の値幅との比':imp/a20,'5日変化':v/u.shift(5).reindex(days,method='ffill',tolerance=pd.Timedelta('4D'))}
y=np.log(rg.reindex(days));print('① 当日の値幅(対数)の説明力 R2: 実際の値幅(5日・20日)だけ → GVZを追加')
for yy in(2023,2024,2025):
    k=(days.year==yy)&v.notna().values&a20.notna().values&np.isfinite(y.values);B=np.c_[np.ones(k.sum()),np.log(a5[k]),np.log(a20[k])];C=np.c_[B,np.log(v[k])]
    r=lambda M:1-((y[k].values-M@np.linalg.lstsq(M,y[k].values,rcond=None)[0])**2).sum()/((y[k]-y[k].mean())**2).sum()
    print(' ',yy,f'{r(B):.3f} → {r(C):.3f}')
s1=lambda x:x.mean()/x.std()*252**.5
print('② 流れの成績(年シャープ)を設計2023-24の3分位で分ける。低/中/高')
for c in Q.columns:
    q=Q[c].reindex(days)
    for n,x in X.items():
        e=np.nanquantile(x[days.year<2025],[1/3,2/3]);b=np.where(x.isna(),-1,np.digitize(x,e))
        o=[]
        for m in((days.year==2023),(days.year==2024),(days.year==2025)): o.append('/'.join(f'{s1(q[m&(b==i)].fillna(0)):+.1f}({(m&(b==i)).sum()})' if (m&(b==i)).sum()>25 else '件数不足' for i in range(3)))
        print(f'  {c:16s} {n:10s}',' | '.join(o))
