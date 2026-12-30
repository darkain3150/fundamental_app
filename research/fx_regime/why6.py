"""Is the unwind edge broad, or a few JPY events? Drop-one-currency, week concentration, trend side vs unwind side."""
from feat import *
M=mkt();T,F,E=table(M,2.,120,4)
def ct(x,w):a=pd.Series(np.asarray(x)).groupby(np.asarray(w)).sum();return a.sum()/np.sqrt((a**2).sum())
T['mid']=T[['gap480','idx20']].mean(axis=1);Q=(T.m-1)//3+1;b1,b2=B1[T.p],B2[T.p]
print('range120 quantiles',T.range120.quantile([.1,.25,.33,.5,.75]).round(2).tolist(),'disp72',T.disp72.quantile([.1,.25,.33,.5]).round(2).tolist(),'mid',T.mid.quantile([.02,.05,.1]).round(2).tolist())
pr=lambda k:f"{T.y[k].mean():+.3f} t{ct(T.y[k],T.w[k]):+.1f} n{k.sum()} Q "+'/'.join(f'{T.y[k&(Q==q)].mean():+.2f}' for q in(1,2,3))
qt=T.range120<T.range120.quantile(.33)
for nm,k in (('unwind >1.5',T.mid<-1.5),('unwind>1.5 & quiet',(T.mid<-1.5)&qt),('trend >1.5',T.mid>1.5),('trend>1.5 & quiet',(T.mid>1.5)&qt)):
    print('\n'+nm,pr(k))
    for i,c in enumerate(CC):o=(b1!=i)&(b2!=i);print('  without',c,pr(k&o),'| only',c,f"{T.y[k&~o].mean():+.3f} n{(k&~o).sum()}")
    g=T[k].groupby('w').y.agg(['sum','size']);g=g.sort_values('sum',ascending=False);print('  weeks',len(g),'positive',(g['sum']>0).sum(),'top3 weeks share of total',round(g['sum'].head(3).sum()/g['sum'].sum(),2),[str(pd.Timestamp(w,unit=M.HT.unit).date()) for w in g.index[:3]],'mean without top3',round((g['sum'].sum()-g['sum'].head(3).sum())/(g['size'].sum()-g['size'].head(3).sum()),3))
