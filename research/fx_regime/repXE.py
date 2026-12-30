import pandas as pd,sys
from base import S
pd.set_option('display.width',230);K=('neutral','breakout','reversal','trendpull')
def X():
    r=pd.concat([pd.read_pickle(f'{S}/LX_{k}.pkl') for k in K]);b=r[r.name=='market now'];print('EXECUTION (units: spreads). market now shortfall',b.set_index('set').shortfall.round(2).to_dict());v=r.pivot(index='name',columns='set',values='saved')[list(K)];t=r.pivot(index='name',columns='set',values='t')[list(K)];g=r.groupby('name')
    o=pd.concat([g.frame.first().str[:26],v.round(2),t.round(1).add_suffix(' t'),g[['fill','adverse','wait','risk']].mean().round(2)],axis=1);o['m']=v.mean(axis=1);print(o.sort_values('m',ascending=False).drop(columns='m').to_string())
def E():
    r=pd.concat([pd.read_pickle(f'{S}/LE_{k}.pkl') for k in K]);v=r.pivot(index='name',columns='set',values='excess')[list(K)];t=r.pivot(index='name',columns='set',values='t')[list(K)];g=r.groupby('name');r['keep']=r.capture-r.capture0;tc=r.pivot(index='name',columns='set',values='tailcut')[list(K)]
    o=pd.concat([g.frame.first().str[:22],(v*100).round(1),t.round(1).add_suffix(' t'),tc.mean(axis=1).round(2).rename('tail+'),(g.keep.mean()*100).round(1),g[['used','hours']].mean().round(2)],axis=1);o['m']=t.mean(axis=1);print('EXIT value left after leaving minus look-away exits, % of day range (NEGATIVE = leaving was right)');print(o.sort_values('m').drop(columns='m').to_string())
if __name__=='__main__':[globals()[a]() for a in sys.argv[1:]]
