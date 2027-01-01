"""93巡目: GLDの資金の流れ。決めごとは TICK_RESULTS.md"""
import pandas as pd,ext2
from gldread import read
def flow():
    r=read()['US GLD Historical Archive'];x=pd.DataFrame(r[1:],columns=r[0]);x=x[x['Date'].notna()];d=pd.to_datetime(x['Date'],format='%d-%b-%Y');t=pd.to_numeric(x['Tonnes of Gold'],errors='coerce');s=pd.Series(t.values,index=d.values);bad=s.isna()|(s<=0);print('行',len(s),'使えない行',int(bad.sum()),'重複',int(s.index.duplicated().sum()),'順番',s.index.is_monotonic_increasing,'2014年からの最大の空き',int(s[~bad]['2014':].index.to_series().diff().dt.days.max()));s=s[~bad]
    y=s.diff(20);z=(y/((y**2).rolling(250).mean()**.5)).clip(-2,2)/2;z.index=z.index+pd.offsets.BusinessDay(3);return z[~z.index.duplicated(keep='last')].dropna()
if __name__=='__main__':
    Z=flow();print(Z['2015':].groupby(Z['2015':].index.year).agg(['mean','count']).round(2).T.to_string());ext2.run(Z,1)
