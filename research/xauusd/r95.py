"""95巡目: 外部の材料10個を選ばずに平均する。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,rb_sig as g,ext2,contextlib,io
import r92,r93,r94
def chg(n,sg,lag):
    x=pd.read_csv(g.R+f'ext68/{n}.csv');s=pd.Series(pd.to_numeric(x.iloc[:,1],errors='coerce').values,index=pd.to_datetime(x.iloc[:,0])).dropna();y=s.diff(20);z=sg*(y/((y**2).rolling(250).mean()**.5)).clip(-2,2)/2;z.index=z.index+pd.offsets.BusinessDay(lag);return z[~z.index.duplicated(keep='last')].dropna()
def mix():
    P={n:chg(n,s,l) for n,s,l in(('DFII10',-1,3),('DGS2',-1,3),('DTWEXBGS',-1,7),('T10YIE',1,3),('DCOILWTICO',1,5),('VIXCLS',1,3))};P['GLD流れ']=r93.flow();P['上乗せ']=r94.sig('A');P['出来高']=r94.sig('B');P['COT']=-r92.crowd().dropna()
    day=pd.bdate_range('2014-06-02','2027-01-01');T=pd.DataFrame({k:v.reindex(v.index.union(day)).ffill(limit=10).reindex(day) for k,v in P.items()});T['COT']=P['COT'].reindex(day.union(P['COT'].index)).ffill(limit=6).reindex(day)
    print('材料の数(年ごとの平均)',T.notna().sum(axis=1).groupby(T.index.year).mean().round(1).to_dict());print('材料どうしの相関の平均',round(float(T.corr().where(~np.eye(10,dtype=bool)).stack().mean()),3))
    m=T.mean(axis=1);return ((m/((m**2).rolling(250).mean()**.5)).clip(-2,2)/2).dropna()
if __name__=='__main__': ext2.run(mix(),1)
