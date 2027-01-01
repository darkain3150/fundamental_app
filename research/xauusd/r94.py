"""94巡目: GLDの上乗せ(A)と売買の偏り(B)。決めごとは TICK_RESULTS.md"""
import sys,pandas as pd,numpy as np,ext2
from gldread import read
def sig(w):
    r=read()['US GLD Historical Archive'];c=list(r[0]);x=pd.DataFrame(r[1:],columns=c);x=x[x['Date'].notna()];x.index=pd.to_datetime(x['Date'],format='%d-%b-%Y');q=lambda n:pd.to_numeric(x[n],errors='coerce')
    if w=='A': s=q(c[6]).dropna();y=s.rolling(5).mean()
    else:
        p,v=q(c[1]),q(c[7]);ok=p.notna()&v.notna()&(v>0);p,v=p[ok],v[ok];y=(np.sign(p.diff())*v).rolling(20).sum()/v.rolling(20).sum()
    print('行',len(y),'2015年から',int(y['2015':].count()),'最大の空き',int(y['2014':].index.to_series().diff().dt.days.max()),y['2015':].describe().round(3).to_dict());z=((y-y.rolling(250).mean())/y.rolling(250).std()).clip(-2,2)/2;z.index=z.index+pd.offsets.BusinessDay(2);return z[~z.index.duplicated(keep='last')].dropna()
if __name__=='__main__': ext2.run(sig(sys.argv[1]),1)
