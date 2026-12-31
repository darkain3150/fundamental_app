from port import *
g=pd.read_excel(S+'ext/gldh.bin',sheet_name='US GLD Historical Archive'); g.index=pd.to_datetime(g['Date'],format='%d-%b-%Y')
t=pd.to_numeric(g['Tonnes of Gold'],errors='coerce'); print('rows',len(t),'non-numeric(holiday) since 2022-06',t['2022-06':].isna().sum()); t=t.dropna()
A=Data('2025-12-31 23:59');D=A.D
def al(x,lag):
    x=x.copy();x.index=x.index+pd.Timedelta(days=lag);return x[~x.index.duplicated(keep='last')].reindex(D.index,method='ffill',limit=5)
nx=(D.c-D.o)/D.atr;n5=(D.c.shift(-4)-D.o)/D.atr
print('IC design 2023-24 (lag2 = conservative, lag1 = sensitivity)')
for lag in (2,1):
  for k in (1,5,20,60):
    s=al(t.pct_change(k),lag);q=pd.concat([s,nx,n5],axis=1)[:'2024-12-31'].dropna();q.columns=list('sab')
    i=q.s.corr(q.a,method='spearman');j=q.s.corr(q.b,method='spearman');print(f'lag{lag} chg{k}: 1d IC{i:.3f} t{i*len(q)**.5:.1f} | 5d IC{j:.3f} t{j*(len(q)/5)**.5:.1f} n{len(q)}')
print('as filter: mean R when GLD flow agrees / disagrees with trade direction (lag2)')
e=signals(A)
for s in ('C1','C2L','C3','C4'):
    q=e[e.s==s];r=A.bt(q.ei,q.d,q.sl,tr=q.tr,xi=q.xi);day=pd.DatetimeIndex(r.t).normalize()
    for k in (5,20):
        f=np.sign(al(t.pct_change(k),2).reindex(day).values)*r.d.values; o=f'{s} chg{k}'
        for nm,m in (('23-24',day.year<2025),('25',day.year==2025)):
            a=r.R[(f>0)&m];b=r.R[(f<0)&m];o+=f' | {nm} agree {a.mean():.3f}({len(a)}) dis {b.mean():.3f}({len(b)}) t{(a.mean()-b.mean())/np.sqrt(a.var()/len(a)+b.var()/len(b)):.1f}'
        print(o)
