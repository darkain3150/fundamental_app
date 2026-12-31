import pandas as pd,glob,os,re,io
S=os.environ['XAU_WORK'].rstrip('/')
def rd(f):
    b=open(f,'rb').read()
    if f.endswith('.partial'): b=b[:b.rfind(b'\n')+1]
    d=pd.read_csv(io.BytesIO(b),header=None,names=['d','t','o','h','l','c','v'])
    d.index=pd.to_datetime(d.d+' '+d.t,format='%Y.%m.%d %H:%M'); d['src']=os.path.basename(f); return d.drop(columns=['d','t'])
for s in ['XAUUSD','XAGUSD','USDJPY']:
    fs=sorted(f for f in glob.glob(S+'/raw/'+s+'*')+glob.glob(S+'/salvage/'+s+'*') if re.search(r'_\d\d\.csv',f))
    d=pd.concat([rd(f) for f in fs]); print(s,len(fs),len(d),d.index[0],d.index[-1],'dup',d.index.duplicated().sum(),'mono',d.index.is_monotonic_increasing,'nan',int(d.iloc[:,:5].isna().sum().sum()),'ohlc_bad',int(((d.h<d[['o','c','l']].max(axis=1))|(d.l>d[['o','c']].min(axis=1))).sum()))
    r=(d.c/d.c.shift()-1).abs(); print(' big moves>1%',[(str(i),round(float(x),4)) for i,x in r[r>.01].items()][:12])
    g=pd.Series(d.index).diff(); g=g.dt.total_seconds()/60; print(' gaps >5min intraday(<1000):',int(((g>5)&(g<1000)&(g!=60)).sum()),' max gap h',g.max()/60)
    big=[(str(d.index[i-1]),round(g[i]/60,1)) for i in g[g>72*60].index]; print(' gaps>72h',big[:20])
    m=d.groupby(d.index.to_period('M')).size(); print(' bars/month',m.min(),m.idxmin(),m.max())
    for a in glob.glob(S+'/raw/'+s+'*_all.csv'):
        A=rd(a); y=a[-12:-8]; B=d.loc[y]; print(' all-vs-month',y,len(A),len(B),A.iloc[:,:5].reset_index(drop=True).equals(B.iloc[:,:5].reset_index(drop=True)))
    d.iloc[:,:5].to_parquet(S+'/'+s+'.pq')
    if s=='XAUUSD':
        print(d.groupby(d.index.year).c.agg(['min','max']))
        h=d.assign(a=d.h-d.l).groupby([d.index.month.isin([1,2,12]),d.index.hour]).a.mean().unstack(0); print(h.round(2).to_string())
        x=d.index.to_series(); f=x.groupby(x.dt.date).agg(['min','max']); print(f['min'].dt.time.value_counts().head(4),f['max'].dt.time.value_counts().head(4))
