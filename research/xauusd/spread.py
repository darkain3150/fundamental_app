"""年別・時刻別の気配の広がり(Dukascopy、1分の終わりの Ask-Bid)。ユーザー提供の EV Trading Labs の表との照合"""
import glob,numpy as np,pandas as pd,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
def tick(f): z=np.load(f);t=z['t']//60000;i=np.flatnonzero(np.r_[t[1:]!=t[:-1],True]);return pd.DataFrame(dict(t=t[i]*60000,s=(z['a'][i]-z['b'][i])/1000))
def mins(a):
    o,tag=a;r=lambda p:pd.concat([pd.read_csv(f) for f in sorted(glob.glob(p))]).drop_duplicates('timestamp').set_index('timestamp').sort_index();b,a=r(o+f'x{tag}b*.csv'),r(o+f'x{tag}a*.csv');i=b.index.intersection(a.index);b,a=b.loc[i],a.loc[i];fl=((b.high==b.low)&(a.high==a.low)).values;c=np.cumsum(np.r_[True,fl[1:]!=fl[:-1]]);k=~(fl&(np.bincount(c)[c]>=30));return pd.DataFrame(dict(t=i.values[k],s=(a.close-b.close).values[k]))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as P: Q=list(P.map(mins,[(g.R+'old/',f'20{y}?') for y in range(17,22)]+[(g.R+'new/',str(y)) for y in(21,22)]))+list(P.map(tick,g.FILES))
    S=pd.concat(Q).drop_duplicates('t').sort_values('t');T=pd.to_datetime(S.t,unit='ms');S=S[T.values<np.datetime64('2026-12-01')];T=pd.to_datetime(S.t,unit='ms');y=T.dt.year;UM={2017:.24,2018:.24,2019:.29,2020:.40,2021:.35,2022:.37,2023:.33,2024:.38,2025:.58,2026:.68};UP={2017:28.3,2018:29.7,2019:33.4,2020:79.,2021:43.,2022:45.8,2023:37.7,2024:44.7,2025:77.7,2026:89.};s=S.s.groupby(y);A=pd.DataFrame(dict(件数=s.size(),中央=s.median(),提供の中央=pd.Series(UM),P90=s.quantile(.9),提供のP90=pd.Series(UP),平均=s.mean()));A['提供P90÷自分']=A['提供のP90']/A.P90;print(A.round(3).to_string());m=(y==2026)&(T.dt.month<=10);print('2026年1〜10月',S.s[m].median().round(3),S.s[m].quantile(.9).round(3));print('0以下',int((S.s<=0).sum()))
    h=g.ny(S.t.values);h=pd.Series(np.asarray(h.hour),index=S.index);print('ニューヨーク時刻ごとの中央($)');print(S.s.groupby([h.values,np.where(y.values<2023,'17-22',y.values.astype(str))]).median().unstack().round(2).to_string());S.to_pickle(g.R+'spread.pkl')
