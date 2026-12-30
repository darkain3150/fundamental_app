from eng import *
A=Data('2024-12-31 23:59');D=A.D;days=D.index[D.atr.notna()]
g=pd.DataFrame(dict(day=A.day,m=A.m,o=A.o,h=A.h,l=A.l,c=A.c))
idx0=pd.Series(np.arange(len(g))).groupby(A.day).agg(['min','max'])
def rng(a,b):
    q=g[(g.m>=a)&(g.m<b)].groupby('day'); return pd.DataFrame(dict(h=q.h.max(),l=q.l.min(),o=q.o.first(),c=q.c.last()))
def tm(day,m): return A.at(pd.DatetimeIndex(day)+pd.to_timedelta(m,unit='m'))
print('--1 session range breakout, exit at day end')
for a,b,w in ((60,600,960),(60,480,960),(960,990,1200),(990,1020,1200),(600,630,900),(120,180,600)):
  R=rng(a,b)
  for xm in (1260,1430):
   for kf in (0.5,1.0):
    ei=[];ed=[];sl=[];xi=[]
    for day in days:
        if day not in R.index: continue
        hi,lo=R.h[day],R.l[day]; i0=np.searchsorted(A.t,np.datetime64(day+pd.Timedelta(minutes=b)));i1=np.searchsorted(A.t,np.datetime64(day+pd.Timedelta(minutes=w)))
        c=A.c[i0:i1]; k=np.flatnonzero((c>hi)|(c<lo))
        if len(k)==0: continue
        i=i0+k[0]; dd=1 if A.c[i]>hi else -1
        ei.append(i+1);ed.append(dd);sl.append(kf*D.atr[day]);xi.append(np.searchsorted(A.t,np.datetime64(day+pd.Timedelta(minutes=xm))))
    st(A.bt(ei,ed,sl,xi=xi),f'ORB {a}-{b} <{w} x{xm} sl{kf}atr')
print('--2 intraday momentum: sign(ret day open->T) hold to X')
for T in (600,900,960,1020,1080,1200):
  for X in (1260,1430):
   if X<=T: continue
   R=rng(60,T); q=R.join(D.atr).dropna(); mv=(q.c-q.o)/q.atr
   for th in (0.3,0.7):
    k=mv.abs()>th; dy=q.index[k]; st(A.bt(tm(dy,T),np.sign(mv[k]).astype(int),0.7*q.atr[k],xi=tm(dy,X)),f'IDM T{T} X{X} th{th}')
print('--3 time drifts (long/short)')
for a,b,dd in ((70,600,1),(720,840,1),(840,1020,-1),(960,1080,-1),(1020,1080,-1),(1140,1430,1),(1260,1430,1),(1380,1439,1)):
    dy=days; st(A.bt(tm(dy,a),np.full(len(dy),dd),0.7*D.atr[dy],xi=tm(dy,b)),f'TOD {a}-{b} {dd}')
print('--4 news 15:30 first 5min candle')
R=rng(930,935).join(D.atr).dropna(); mv=(R.c-R.o)/R.atr
for th in (0.15,0.3):
  for X in (990,1080,1260):
    k=mv.abs()>th;dy=R.index[k]
    st(A.bt(tm(dy,935),np.sign(mv[k]).astype(int),0.4*R.atr[k],xi=tm(dy,X)),f'NEWS cont th{th} X{X}')
print('--5 trend: Donchian on 4h closes')
h4=A.d.set_index('srv').resample('4h').agg({'h':'max','l':'min','c':'last'}).dropna()
atr4=(h4.h-h4.l).rolling(30).mean()
for n in (20,40,80,120):
  hi=h4.h.rolling(n).max().shift();lo=h4.l.rolling(n).min().shift()
  sg=np.where(h4.c>hi,1,np.where(h4.c<lo,-1,0)); k=(sg!=0)&atr4.notna().values
  ei=A.at(h4.index[k]+pd.Timedelta(hours=4))
  for sl,tr in ((3,3),(3,6),(5,8)):
    st(A.bt(ei,sg[k],sl*atr4[k],tr=tr*atr4[k]),f'DON{n} sl{sl} tr{tr}')
print('--6 mean reversion: z of 15m close vs ema')
m15=A.d.set_index('srv').resample('15min').agg({'h':'max','l':'min','c':'last'}).dropna()
for sp in (20,50,100):
  e=m15.c.ewm(span=sp).mean(); s=(m15.c-e); sd=s.rolling(200).std(); z=s/sd
  for th in (2.,3.):
   for sess,(a,b) in dict(asia=(2,9),eu=(9,15),us=(15,22)).items():
    k=(z.abs()>th)&(z.abs().shift()<=th)&(m15.index.hour>=a)&(m15.index.hour<b)
    ei=A.at(m15.index[k]+pd.Timedelta(minutes=15)); st(A.bt(ei,-np.sign(z[k]).astype(int),2*sd[k],tp=1.5*sd[k],xi=ei+240),f'MR{sp} z{th} {sess}')
