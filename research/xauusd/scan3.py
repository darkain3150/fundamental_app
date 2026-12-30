from eng import *
A=Data('2024-12-31 23:59');D=A.D
def tm(day,m): return A.at(pd.DatetimeIndex(day)+pd.to_timedelta(m,unit='m'))
g=pd.DataFrame(dict(day=A.day,m=A.m,o=A.o,h=A.h,l=A.l,c=A.c))
def rng(a,b):
    q=g[(g.m>=a)&(g.m<b)].groupby('day'); return pd.DataFrame(dict(h=q.h.max(),l=q.l.min(),o=q.o.first(),c=q.c.last()))
pc=D.c.shift()
print('--A IDM neighbourhood (base=prev close), t-stat grid, exit 23:30, SL .7atr'); 
for T in (840,870,900,930,960,990,1020,1050):
    R=rng(60,T).join(D.atr).join(pc.rename('pc')).dropna(); mv=(R.c-R.pc)/R.atr; row=[]
    for th in (.2,.3,.4,.5,.6,.7,.8):
        k=mv.abs()>th; dy=R.index[k]; q=A.bt(tm(dy,T),np.sign(mv[k]).astype(int),0.7*R.atr[k],xi=tm(dy,1410)); row.append('%.2f/%.1f/%d'%(q.R.mean(),q.R.mean()/q.R.std()*len(q)**.5,len(q)))
    print(T,row)
print('--B daily: strong close day -> next days')
rg=(D.h-D.l)/D.atr; clv=(D.c-D.l)/(D.h-D.l); mv=(D.c-pc)/D.atr
nd=D.index.to_series().shift(-1); x3=D.index.to_series().shift(-3)
for nm,k,dd in (('strong up',(mv>.7)&(clv>.8),1),('strong dn',(mv<-.7)&(clv<.2),-1),('NR7 up',None,0)):
    if k is None: continue
    for h,xx in ((1,nd),(3,x3)):
        kk=k&xx.notna()&D.atr.notna(); st(A.bt(tm(nd[kk],70),np.full(kk.sum(),dd),1.*D.atr[kk],xi=tm(xx[kk],1410)),f'{nm} hold{h}')
print('--C prev day high/low breakout by trend & compression')
def brk(H,L,filt,a=130,b=1200,sl=.5,x=1410,tr=0,side=None):
    ei=[];ed=[];s=[];xi=[]
    for day in D.index[D.atr.notna()&filt.fillna(False)]:
        i0,i1,ix=tm([day],a)[0],tm([day],b)[0],tm([day],x)[0]; c=A.c[i0:i1]; k=np.flatnonzero((c>H[day])|(c<L[day]))
        if len(k)==0: continue
        i=i0+k[0]; dd=1 if A.c[i]>H[day] else -1
        if side is not None and side[day]!=dd: continue
        ei.append(i+1);ed.append(dd);s.append(sl*D.atr[day]);xi.append(ix)
    return A.bt(ei,ed,s,xi=xi,tr=np.array(s)*tr)
H,L=D.h.shift(),D.l.shift(); al=pd.Series(True,D.index); tnd=np.sign(pc-pc.rolling(50).mean()); nr=(rg.shift()<.7); wide=(rg.shift()>1.2)
m5=np.sign(pc-pc.shift(5))
for nm,f,sd in (('all',al,None),('NR prev<.7',nr,None),('wide prev',wide,None),('with ma50',al,tnd),('with mom5',al,m5)):
    for sl in (.5,1.): st(brk(H,L,f,sl=sl,side=sd),f'PDHL {nm} sl{sl}')
print('--D pullback in trend: 1h, price>ma, dips k*atr below 24h high then buy; mirror')
h1=A.d.set_index('srv').resample('1h').agg({'h':'max','l':'min','c':'last'}).dropna(); a1=(h1.h-h1.l).rolling(120).mean()
for ma in (200,500):
    e=h1.c.rolling(ma).mean()
    for kk in (3,5):
        up=(h1.c>e)&(h1.c<h1.h.rolling(24).max()-kk*a1); dn=(h1.c<e)&(h1.c>h1.l.rolling(24).min()+kk*a1)
        s=np.where(up&~up.shift(fill_value=False),1,np.where(dn&~dn.shift(fill_value=False),-1,0)); k=(s!=0)&a1.notna().values
        ei=A.at(h1.index[k]+pd.Timedelta('1h')); st(A.bt(ei,s[k],4*a1[k],tp=4*a1[k],xi=ei+2760),f'PB ma{ma} k{kk}')
print('--E 1h donchian w/ trail');
for n in (24,48,120,240):
    hi=h1.h.rolling(n).max().shift();lo=h1.l.rolling(n).min().shift(); s=np.where(h1.c>hi,1,np.where(h1.c<lo,-1,0));k=(s!=0)&a1.notna().values
    ei=A.at(h1.index[k]+pd.Timedelta('1h'))
    for sl,tr in ((3,6),(5,10)): st(A.bt(ei,s[k],sl*a1[k],tr=tr*a1[k]),f'D1h{n} {sl}/{tr}')
