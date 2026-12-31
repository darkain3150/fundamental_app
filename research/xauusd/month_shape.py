import sys;sys.path.insert(0,'.')
from user_h4_chk import *
import user_h4
T,D=user_h4.run();m=pd.Series(D,DS).loc['2023-03-01':];m=m.groupby(m.index.to_period('M')).sum()
q=pd.DataFrame(dict(o=o,h=h,l=l,c=c),index=t);d=q.resample('1D').agg(dict(o='first',h='max',l='min',c='last')).dropna();p=d.index.to_period('M')
R=pd.DataFrame({'騰落%':d.c.groupby(p).last().pct_change()*100,'進み':(d.c.groupby(p).last().diff().abs())/d.c.diff().abs().groupby(p).sum(),'日の値幅%':((d.h-d.l)/d.c.shift()*100).groupby(p).mean(),'月の高安幅%':(d.h.groupby(p).max()/d.l.groupby(p).min()-1)*100}).reindex(m.index);R['R']=m;T['月']=t[T.i].to_period('M');R['回']=T.groupby('月').size();R['損切']=T[T.損益<0].groupby('月').size()
print(R.round(2).to_string());print(R.groupby(R.R<0).median().round(2).to_string())
