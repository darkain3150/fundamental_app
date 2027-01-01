"""96巡目: 予想変動率と実際の変動率の差。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,rb_sig as g,ext2
from gldread import read
def vrp():
    x=pd.read_csv(g.R+'ext68/GVZCLS.csv');v=pd.Series(pd.to_numeric(x.iloc[:,1],errors='coerce').values,index=pd.to_datetime(x.iloc[:,0])).dropna()
    r=read()['US GLD Historical Archive'];p=pd.Series([a[1] for a in r[1:] if a[0]],index=pd.to_datetime([a[0] for a in r[1:] if a[0]],format='%d-%b-%Y'));p=pd.to_numeric(p,errors='coerce').dropna();rv=np.log(p).diff().rolling(20).std()*np.sqrt(252)*100
    y=(v-rv).dropna();print('行',len(y),'最大の空き',int(y.index.to_series().diff().dt.days.max()),'年平均',y.groupby(y.index.year).mean().round(1).to_dict());z=((y-y.rolling(250).mean())/y.rolling(250).std()).clip(-2,2)/2;z.index=z.index+pd.offsets.BusinessDay(3);return z[~z.index.duplicated(keep='last')].dropna()
if __name__=='__main__': ext2.run(vrp(),1)
