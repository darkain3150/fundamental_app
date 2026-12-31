import pandas as pd,numpy as np
S=__import__('os').environ['XAU_WORK'].rstrip('/')+'/'
d=pd.read_parquet(S+'XAUUSD_u.pq').set_index('srv')[:'2024-12-31']
x=d[d.index.hour==1]; p=x.assign(m=x.index.minute).pivot_table(index=x.index.date,columns='m',values='c'); o=x.groupby(x.index.date).o.first()
prev=d.groupby(d.index.date).c.last().shift()
print('gap prevclose->open bps',((o/prev-1)*1e4).describe().round(2).to_dict())
for m in (0,1,2,4,9,14,19,29,44,59):
    r=(p[m]/o-1)*1e4; print('open->min',m,round(r.mean(),2),'med',round(r.median(),2),'| prevclose->',round(((p[m]/prev-1)*1e4).mean(),2))
for a,b in ((4,59),(9,59),(19,59),(29,59)):
    r=((p[b]/p[a]-1)*1e4).dropna(); 
    print(a,b,r.mean().round(2),'t',round(r.mean()/r.std()*len(r)**.5,2),'cost~1.9')
