"""50巡目の確かめ: 休止をまたぐ買いの利益が、気配の広がりの見せかけでないか。元のティックから 16:50 と 18:35 の Ask・Bid を取る"""
import numpy as np,pandas as pd,tk
from concurrent.futures import ProcessPoolExecutor
def wk(fn):
    t,a,b,_,_=tk.load(fn);out=[]
    for d in pd.date_range(pd.to_datetime(t[0],unit='ms').normalize(),periods=7):
        if d.dayofweek>3: continue
        T=[pd.Timestamp(f'{d.date()} {h}',tz='America/New_York').value//10**6 for h in('16:50','18:35')];i=np.searchsorted(t,T)
        if i[1]<len(t) and t[i[0]]-T[0]<300000 and t[i[1]]-T[1]<300000: out.append((d,a[i[0]],b[i[0]],a[i[1]],b[i[1]]))
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as P: X=pd.DataFrame(sum(P.map(wk,tk.weeks('2022-01-01')),[]),columns=['d','a0','b0','a1','b1'])
    for c in('a0','b0','a1','b1'): X[c]=X[c]/100.
    X['中値']=(X.a1+X.b1-X.a0-X.b0)/2;X['Bidだけ']=X.b1-X.b0;X['実スプレッド']=X.b1-X.a0;X['指定費用']=X.中値-4;X['広がり16:50']=X.a0-X.b0;X['広がり18:35']=X.a1-X.b1
    print(len(X),'pips の平均');print(X.groupby(X.d.dt.year)[['中値','Bidだけ','実スプレッド','指定費用']].mean().round(2).to_string());print(X.groupby(X.d.dt.year)[['中値','広がり16:50','広がり18:35']].median().round(2).to_string());print('値段の中央($)',(X.groupby(X.d.dt.year).b0.median()/10).round(0).to_dict(),'スワップ年1%あたり(pips)',(X.groupby(X.d.dt.year).b0.median()*.01/365).round(2).to_dict())
    X['曜']=X.d.dt.dayofweek.map(dict(enumerate('月火水木')));G=X.groupby([X.d.dt.year,'曜']).中値;print('曜日ごとの中値(pips) 平均\n',G.mean().unstack()[list('月火水木')].round(1).to_string(),'\n中央\n',G.median().unstack()[list('月火水木')].round(1).to_string(),'\n標準誤差\n',G.sem().unstack()[list('月火水木')].round(1).to_string());Z=X.中値/X.b0*365/10*1000/100;print('値段に対する年率%(1日あたり×365) 平均',(X.中値/(X.b0)*365*100).groupby(X.d.dt.year).mean().round(1).to_dict(),'中央',(X.中値/X.b0*365*100).groupby(X.d.dt.year).median().round(1).to_dict())
