"""T002 検査5・6と探索的な枝 X1〜X5。"""
from regime import *
from port import go,line,NM
import warnings;warnings.simplefilter('ignore')
def show(nm,b,g):
    y=pd.DatetimeIndex(b.t).year;o=f'   {nm:22s}'
    for p,m in (('23-24',y<2025),('25',y==2025)):
        a,c=b.R.values[g&m],b.R.values[~g&m];x,t,md=welch(a,c);o+=f' | {p} 該当{a.mean() if len(a) else np.nan:+.3f}({len(a)}) 他{c.mean():+.3f}({len(c)}) t{t:+.1f} 最小差{md:.2f}'
    print(o)
A=Data('2025-12-31 23:59');D=A.D;f=scores(D);e=signals(A);B={}
for s in('C1','C3','C4'):
    q=e[e.s==s];b=A.bt(q.ei,q.d,q.sl,tr=q.tr,xi=q.xi);b['s']=s;b['day']=pd.DatetimeIndex(b.t).normalize();B[s]=b
B['全部']=pd.concat(B.values(),ignore_index=True);on=lambda x,b:x.reindex(b.day).values
ge=A.d[A.m<=915].groupby(A.day[A.m<=915]).c.last();j=pd.concat([np.log(ge).diff(),np.log(dxy()).diff()],axis=1,sort=True).dropna();rc=j.iloc[:,0].rolling(60).corr(j.iloc[:,1]).shift().reindex(D.index,method='ffill')
print('X1 L2一致の成績を、相関が効いている時(該当)とそれ以外で比較')
for k,b in B.items(): v=(on(f.L2,b)*b.d.values>0);w=b[v];show(k+' L2一致',w,on(rc,w)<-.4)
print('X2 ドル円の当日の動きが金の方向と整合=該当')
u=pd.read_parquet(S+'USDJPY_u.pq').set_index('srv').c;pc=u.resample('1D').last().dropna().shift()
for k,b in B.items():
    t=pd.DatetimeIndex(b.t)-pd.Timedelta('1min');now=u.reindex(t,method='ffill',tolerance=pd.Timedelta('10min')).values;mv=now/pc.reindex(b.day).values-1;ok=np.isfinite(mv);show(k,b[ok],((-mv*b.d.values)>0)[ok])
print('X3 売りだけ: 乖離日=該当')
for k,b in B.items(): w=b[b.d<0];show(k+' 売り',w,on(f.L2b,w)==1)
import os
if os.path.exists(X2+'gdelt.csv'):
    print('X4 GDELT 対立割合の上振れ=該当')
    g=pd.read_csv(X2+'gdelt.csv');print('   取得失敗',int(g.err.notna().sum()),'/',len(g));g.index=pd.to_datetime(g.t.astype(str),format='%Y%m%d%H%M%S');g=g.mshare.resample('1D').mean();z=(g.rolling(3,min_periods=2).mean()-g.rolling(90,min_periods=60).mean())/g.rolling(90,min_periods=60).std();z=z.shift().reindex(D.index)
    r=(D.h-D.l)/D.atr;n1=(D.c-D.o)/D.atr
    for p,m in(('23-24',D.index.year<2025),('25',D.index.year==2025)): print('  ',p,'値幅/ATR 上振れ日%.2f 他%.2f'%(r[m&(z>1)].mean(),r[m&(z<=1)].mean()),'金の当日%+.2f / %+.2f'%(n1[m&(z>1)].mean(),n1[m&(z<=1)].mean()),'件数',int((m&(z>1)).sum()),int((m&(z<=1)).sum()))
    for k,b in B.items(): w=b[on(z,b)==on(z,b)];show(k,w,on(z,w)>1)
else: print('X4 GDELT未取得')
print('X5 季節性: GLD月別平均%(2005-15 / 2016-25)')
h=pd.read_excel(S+'ext/gldh.bin',sheet_name='US GLD Historical Archive');h.index=pd.to_datetime(h['Date'],format='%d-%b-%Y');h=pd.to_numeric(h['Closing Price'],errors='coerce').dropna().resample('ME').last().pct_change()*100
a,c=[h[p:q].groupby(h[p:q].index.month).mean() for p,q in(('2005','2015'),('2016','2025'))];print('  ',{m:(round(a[m],1),round(c[m],1)) for m in a.index},'両期間の順位相関 %.2f'%a.corr(c,method='spearman'))
print('5) 指標: 2025年 CPI/NFP/PCE')
ev=pd.read_csv(X2+'events.csv',header=None,names=['n','d','c']);ev=ev[ev.c!='N/A'];ev['t']=pd.to_datetime(ev.d+' '+ev.c)+pd.Timedelta(hours=8);ev=ev[ev.t.dt.year==2025].drop_duplicates('t').sort_values('t').reset_index(drop=True);T=ev.t.values
M=A.d.set_index('srv');rng=lambda t,a,b:(lambda x:x.h.max()-x.l.min() if len(x) else np.nan)(M[t+pd.Timedelta(minutes=a):t+pd.Timedelta(minutes=b-1)])
nd=[d for d in D.index if d.year==2025 and d not in set(ev.t.dt.normalize())]
for a,b in((-60,0),(0,5),(5,60),(60,480)):
    x=[rng(t,a,b)/D.atr[t.normalize()] for t in ev.t];q=[rng(d+pd.Timedelta(minutes=930),a,b)/D.atr[d] for d in nd];print(f'   {a:+d}〜{b:+d}分 値幅/ATR 発表日{np.nanmedian(x):.3f} 平常日{np.nanmedian(q):.3f} 倍率{np.nanmedian(x)/np.nanmedian(q):.2f} (n{len(x)})')
nr=lambda b,lo,hi:np.array([((T-t)/np.timedelta64(1,'m')>=-hi).__and__((T-t)/np.timedelta64(1,'m')<=-lo).any() for t in b.t.values])
for k,b in B.items():
    b=b[pd.DatetimeIndex(b.t).year==2025]
    inw=nr(b,-60,30);thru=np.array([((T>t)&(T<x)).any() for t,x in zip(b.t.values,b.xt.values)])
    for nm,g in(('前60〜後30分に新規',inw),('発表をまたいで保有',thru)): a,c=b.R[g],b.R[~g];x,t,md=welch(a.values,c.values);print(f'   {k} {nm}: {a.mean():+.3f}({len(a)}) 他{c.mean():+.3f}({len(c)}) t{t:+.1f} 最小差{md:.2f}  最悪R {a.min() if len(a) else np.nan:.2f}/{c.min():.2f}')
i=A.at(ev.t+pd.Timedelta('60min'));p0=A.c[A.at(ev.t)-1];atr=D.atr.reindex(ev.t.dt.normalize()).values;dd=np.sign(A.c[i-1]-p0).astype(int);x=A.at(ev.t.dt.normalize()+pd.Timedelta(minutes=1410));uj=np.sign(u.reindex(ev.t+pd.Timedelta('59min'),method='ffill').values-u.reindex(ev.t-pd.Timedelta('1min'),method='ffill').values)
for nm,d in(('金の60分後の方向',dd),('ドル円の逆方向',-uj.astype(int)),('両者一致のみ',np.where(dd==-uj,dd,0))):
    ok=d!=0;b=A.bt(i[ok],d[ok],.7*atr[ok],xi=x[ok]);print(f'   発表60分後に入る {nm}: 平均R{b.R.mean():+.3f} n{len(b)} t{b.R.mean()/b.R.std()*len(b)**.5:+.1f} 最小差{2.8*b.R.std()/len(b)**.5:.2f}')
print('6) 口座(参考): 合計スコアが逆の時に0.5倍、他の割引')
day=pd.DatetimeIndex(A.t[e.ei]).normalize();C=dict(A=dict(risk=(.005,.005,.005,0,0),lock=0.),B=dict(risk=(.004,.004,.004,.002,0),maxpos=(1,2,1,1,1),lock=.021))
v={'割引なし':np.ones(len(e)),'合計逆で0.5倍':np.where(f.TOTAL.reindex(day).values*e.d.values<0,.5,1),'ドル(L2)逆で0.5倍':np.where(f.L2.reindex(day).values*e.d.values<0,.5,1),'指標前60〜後30分は停止':np.where(nr(pd.DataFrame(dict(t=A.t[e.ei])),-60,30),0,1)}
for n,p in C.items():
    for k,m in v.items(): line(go(A,e,dlim=.03,tlim=.065,mult=pd.Series(m,e.index),**p),f'{n} {k}')
