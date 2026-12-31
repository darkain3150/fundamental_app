from eng import *
import json
E='2024-12-31 23:59'
A=Data(E);D=A.D
f={}
for s in ('XAUUSD','XAGUSD','USDJPY'):
    d=pd.read_parquet(S+s+'_u.pq').set_index('srv')[:E]; f[s]=d.c.resample('5min').last()
F=pd.DataFrame(f).dropna(); r=np.log(F).diff(); r[(F.index.to_series().diff()!=pd.Timedelta('5min')).values]=np.nan
sd=r.rolling(288,min_periods=100).std().shift(); z=(r/sd)
print('--lead-lag 5m: corr(x_t , gold_{t+k})')
for s in F: print(s,[round(z[s].corr(z.XAUUSD.shift(-k)),4) for k in (0,1,2,3,6)], 'se',round(len(z)**-.5,4))
# trade lead-lag: silver big move with gold lagging; usdjpy big move w/ gold lagging
for s,sg in (('XAGUSD',1),('USDJPY',-1)):
  for w in (3,12):
    zz=r.rolling(w).sum()/(sd*np.sqrt(w)); 
    for th in (3,4):
      k=(zz[s].abs()>th)&(zz.XAUUSD*np.sign(zz[s])*sg<1)&(zz[s].abs().shift()<=th)
      t=F.index[k]; dd=(sg*np.sign(zz[s][k])).astype(int).values
      ei=A.at(t+pd.Timedelta('5min')); a=sd.XAUUSD[k].values*F.XAUUSD[k].values
      for hh in (60,240): st(A.bt(ei,dd,12*a,xi=ei+hh),f'LL {s} w{w} th{th} h{hh}')
print('--macro daily: signal known before day open; long/short gold for the next day')
def fr(n):
    x=pd.read_csv(S+f'ext/{n}.csv',index_col=0,parse_dates=True).iloc[:,0]; return pd.to_numeric(x,errors='coerce').dropna()
idx=D.index
def al(x,lag): # value dated T usable from the day T+lag calendar days
    x=x.copy(); x.index=x.index+pd.Timedelta(days=lag); return x[~x.index.duplicated(keep='last')].reindex(idx,method='ffill',limit=7)
sig={}
for n in ('DFII10','DGS2','T10YIE'):
    x=fr(n)
    for k in (5,20): sig[f'{n} chg{k}']=al(x.diff(k),2)*(1 if n=='T10YIE' else -1)
v=fr('GVZCLS');sig['GVZ lvl-ma20']=al(v-v.rolling(20).mean(),2);sig['VIX chg5']=al(fr('VIXCLS').diff(5),2)
dx=fr('DTWEXBGS');
for k in (5,20): sig[f'TWUSD chg{k}']=-al(dx.pct_change(k),8)
import glob
ux=pd.read_csv(glob.glob('/root/.claude/uploads/*/d48ca60d-usd_i_d.csv')[0],index_col=0,parse_dates=True).Close
for k in (1,5,20): sig[f'USD_I chg{k}']=-al(ux.pct_change(k),1)
c=pd.DataFrame(json.load(open(S+'ext/cot_disagg.json'))); c.index=pd.to_datetime(c.report_date_as_yyyy_mm_dd); c=c.sort_index()
c=c[~c.index.duplicated()]; num=lambda n:c[n].astype(float)
mm=(num('m_money_positions_long_all')-num('m_money_positions_short_all'))/num('open_interest_all')
sig['COT mm chg1w']=al(mm.diff(),6);sig['COT mm chg4w']=al(mm.diff(4),6);sig['COT mm lvl z52 (contra)']=-al((mm-mm.rolling(30).mean())/mm.rolling(30).std(),6)
g=D.c
for k in (1,5,10,20,60): sig[f'gold mom{k}']=al(g.pct_change(k),1)
gs=pd.read_parquet(S+'XAGUSD_u.pq').set_index('srv').c[:E].resample('1D').last().dropna()
for k in (5,20): sig[f'silver mom{k}']=al(gs.pct_change(k),1)
nx=(D.c-D.o)/D.atr; n5=(D.c.shift(-4)-D.o)/D.atr
print('sig                     IC1d  t | IC5d t(nonovl) | long-short signed mean R/day 2023, 2024')
for n,s in sig.items():
    q=pd.concat([s,nx,n5],axis=1).dropna(); q.columns=['s','a','b']; i1=q.s.corr(q.a,method='spearman');i5=q.s.corr(q.b,method='spearman'); w=np.sign(q.s)*(q.a)
    print(f'{n:26s} {i1:.3f} {i1*len(q)**.5:.1f} | {i5:.3f} {i5*(len(q)/5)**.5:.1f} |',w.groupby(w.index.year).mean().round(3).to_dict(),'n',len(q))
# identity check of USD_I vs broad dollar
j=pd.concat([np.log(ux).diff(),np.log(dx).diff()],axis=1).dropna(); print('USD_I vs FRED broad USD daily ret corr',j.corr().iloc[0,1].round(3),'level',ux.iloc[0],dx[ux.index[0]:].iloc[0])
