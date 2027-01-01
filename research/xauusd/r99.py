"""99巡目: 人民元の向き。決めごとは TICK_RESULTS.md"""
import glob,os,pandas as pd,numpy as np,rb_sig as g,ext2
def cnh():
    d=pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f'{g.R}mk/usdcnh_*.csv')) if os.path.getsize(p)>50]);d=d.drop_duplicates('timestamp').sort_values('timestamp');d=d[(d.high>d.low)|(d.close!=d.close.shift())]
    z=g.ny(d.timestamp.values+3600000-1);z=pd.DatetimeIndex(z.tz_localize(None) if z.tz is not None else z);s=pd.Series(d.close.values,index=(z+pd.Timedelta('7h')).normalize());s=s.groupby(level=0).last();s=s[s.index.dayofweek<5];print('足',len(d),'日',len(s),s.index[0],s.index[-1],'最大の空き',int(s.index.to_series().diff().dt.days.max()),'年末の値',s.groupby(s.index.year).last().round(3).to_dict())
    y=s.diff(20);z=(y/((y**2).rolling(250).mean()**.5)).clip(-2,2)/2;z.index=z.index+pd.offsets.BusinessDay(1);return z[~z.index.duplicated(keep='last')].dropna()
if __name__=='__main__': ext2.run(cnh(),1)
