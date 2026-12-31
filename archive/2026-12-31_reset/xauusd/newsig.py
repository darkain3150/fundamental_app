"""PREREG_NEW.md の E1〜E12。各シグナルは (ei,d,sl,tp,tr,xi)。"""
from eng import *
def gen(A):
    D=A.D;V=D[D.atr.notna()];g=pd.DataFrame(dict(day=A.day,m=A.m,h=A.h,l=A.l,c=A.c));O={}
    n=len(A.t);days=D.index;nxt=dict(zip(days[:-1],days[1:]))
    tm=lambda d,m:int(np.searchsorted(A.t,np.datetime64(d+pd.Timedelta(minutes=m)).astype(A.t.dtype)))
    def add(k,i,d,sl,xi,tp=0,tr=0):
        if i<n-1 and sl>0 and xi>i: O.setdefault(k,[]).append((i,int(d),sl,tp,tr,xi))
    ok=lambda i,d,m:i<n and A.day[i]==d.to_datetime64() and A.m[i]<=m+5
    pc=D.c.shift();H=D.h.shift();L=D.l.shift()
    q=g[(g.m>=60)&(g.m<480)].groupby('day');R=pd.DataFrame(dict(h=q.h.max(),l=q.l.min()))
    b5=A.m%5==4
    def fail(d,hi,lo,m0,m1,k,mid,opp,a):
        i0,i1=tm(d,m0),tm(d,m1);ix=np.arange(i0,i1)[b5[i0:i1]];st0=0;j0=0
        for i in ix:
            c=A.c[i]
            if st0==0:
                if c>hi: st0=1;j0=i
                elif c<lo: st0=-1;j0=i
            else:
                if A.t[i]-A.t[j0]>np.timedelta64(60,'m'): return
                if (st0>0 and c<hi) or (st0<0 and c>lo):
                    if i+1>=n: return
                    ex=A.h[j0-4:i+1].max() if st0>0 else A.l[j0-4:i+1].min();e=A.o[i+1];sl=abs(ex-e)+.05*a+.3
                    add(k+'a',i+1,-st0,sl,tm(d,1410));t=(e-(mid if mid else lo)) if st0>0 else ((mid if mid else hi)-e)
                    if t>.4: add(k+'b',i+1,-st0,sl,tm(d,1410),tp=t)
                    return
    # ロンドン時刻→サーバー時刻
    def ldn(d,hh,mm):
        u=pd.Timestamp(d.year,d.month,d.day,hh,mm).tz_localize('Europe/London').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7);return int((u-d).total_seconds()//60)
    def utc(d,hh,mm): u=pd.Timestamp(d.year,d.month,d.day,hh,mm).tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7);return int((u-d).total_seconds()//60)
    # E6 の4時間レンジ(15分ごと)
    s=A.d.set_index('srv');r15=s.resample('15min').agg({'h':'max','l':'min'}).dropna();r4h=r15.h.rolling(16).max();r4l=r15.l.rolling(16).min();w=(r4h-r4l)
    rk=w.groupby(r15.index.time).transform(lambda x:x.rolling(20).quantile(.2).shift());sq=(w<=rk)&(r15.index.to_series().diff(15)==pd.Timedelta('225min'))
    ma50=D.c.rolling(50).mean();lo3=D.c.rolling(3).min();hi3=D.c.rolling(3).max()
    ext={x:pd.read_parquet(S+f+'_u.pq').set_index('srv').c for x,f in(('a','XAGUSD'),('b','USDJPY'))};mv15=pd.DataFrame({'g':{d:(A.c[tm(d,900)-1]/pc[d]-1) for d in days[1:] if ok(tm(d,900),d,900)}})
    for x,u in ext.items():
        pcx=u.resample('1D').last().dropna();v=u.reindex(mv15.index+pd.Timedelta(minutes=899),method='ffill',tolerance=pd.Timedelta('10min'));mv15[x]=v.values/pcx.shift().reindex(mv15.index).values-1
    for d in V.index:
        a=D.atr[d];x30=tm(d,1410)
        fail(d,H[d],L[d],130,1200,'E1',(H[d]+L[d])/2,None,a)
        if d in R.index: fail(d,R.h[d],R.l[d],480,960,'E2',None,True,a)
        f=ldn(d,15,0);i=tm(d,f-60);j=tm(d,f)
        if ok(i,d,f-60) and ok(j,d,f):
            add('E3a',i,-1,.5*a,j);add('E3b',j,1,.5*a,tm(d,f+120));m=(A.c[j-1]-A.o[i])/a
            if abs(m)>.2: add('E3c',j,-np.sign(m),.5*a,tm(d,f+120))
        f=ldn(d,10,30);i=tm(d,f-60);j=tm(d,f)
        if ok(i,d,f-60) and ok(j,d,f):
            m=(A.c[j-1]-A.o[i])/a
            if abs(m)>.2: add('E3d',j,-np.sign(m),.5*a,tm(d,f+120))
        p=[utc(d,1,0),utc(d,2,15),utc(d,6,15)];i=[tm(d,x) for x in p]
        if all(ok(y,d,x) for y,x in zip(i,p)): add('E4a',i[0],1,.5*a,i[1]);add('E4b',i[1],1,.5*a,i[2])
        i=tm(d,1380)
        if d in nxt and ok(i,d,1380): add('E5',i,1,a,tm(nxt[d],600))
        for t in range(540,1080,15):
            T=d+pd.Timedelta(minutes=t-15)
            if T in sq.index and sq[T]:
                i0,i1=tm(d,t),tm(d,1080);hi,lo=r4h[T],r4l[T];ix=np.arange(i0,i1);c=A.c[i0:i1];k=np.flatnonzero((c>hi)|(c<lo))
                if len(k): i=ix[k[0]];dd=1 if A.c[i]>hi else -1;sl=abs(A.c[i]-(lo if dd>0 else hi));add('E6a',i+1,dd,sl,x30);add('E6b',i+1,dd,sl,x30,tr=sl)
                break
        i=days.get_loc(d)-1;y=days[i]
        if i>=50:
            sgn=1 if (D.c[y]>ma50[y] and D.c[y]<=lo3[y]) else -1 if (D.c[y]<ma50[y] and D.c[y]>=hi3[y]) else 0
            if sgn:
                xx=None
                for j in range(i+1,min(i+6,len(days))):
                    z,zp=days[j],days[j-1]
                    if j==i+5 or (sgn>0 and D.c[z]>D.h[zp]) or (sgn<0 and D.c[z]<D.l[zp]): xx=days[j+1] if j+1<len(days) else None;break
                if xx is not None:
                    add('E7a',tm(d,120),sgn,1.5*a,tm(xx,120))
                    if sgn>0: add('E7b',tm(d,120),1,1.5*a,tm(xx,120))
        if d in mv15.index:
            loc=mv15.index.get_loc(d)
            for x in 'ab':
                z=mv15[['g',x]].iloc[max(0,loc-60):loc].dropna()
                if len(z)<50 or not np.isfinite(mv15[x][d]): continue
                b=np.polyfit(z[x],z.g,1);rs=z.g-np.polyval(b,z[x]);e=mv15.g[d]-np.polyval(b,mv15[x][d])
                if abs(e)>1.5*rs.std(): add('E8'+x,tm(d,900),-np.sign(e),.7*a,x30)
        if d.dayofweek==4: add('E9b',tm(d,120),1,.7*a,x30)
        i=tm(d,1260)
        if ok(i,d,1260):
            m=(A.c[tm(d,990)-1]-pc[d])/a
            if abs(m)>.3: add('E10',i,np.sign(m),.4*a,tm(d,1380))
        i0,i1=tm(d,130),tm(d,1200);ix=np.arange(i0,i1)[b5[i0:i1]]
        if len(ix):
            c=A.c[ix];b=np.floor(A.o[i0]/50)*50;k=np.flatnonzero((c>b+50+.05*a)|(c<b-.05*a))
            if len(k): i=ix[k[0]];dd=1 if A.c[i]>b+50 else -1;add('E11a',i+1,dd,.5*a,x30);add('E11b',i+1,-dd,.5*a,x30)
        if d.dayofweek==0:
            i=tm(d,130);m=(D.o[d]-pc[d])/a
            if abs(m)>.2 and ok(i,d,130): add('E12',i,-np.sign(m),.7*a,x30)
    wk=days[days.dayofweek<5];M=pd.Series(wk,wk).groupby(wk.to_period('M')).apply(list)
    for p,nq in zip(M.iloc[:-1],M.iloc[1:]):
        if len(p)>5 and len(nq)>3 and np.isfinite(D.atr[p[-2]]): add('E9a',tm(p[-2],120),1,1.5*D.atr[p[-2]],tm(nq[2],1410))
    return O
def table(A,O,E):
    from events import blocked
    out={}
    for k,v in O.items():
        q=pd.DataFrame(v,columns=['ei','d','sl','tp','tr','xi']).sort_values('ei');q=q[~blocked(A.t[q.ei],E)];b=A.bt(q.ei,q.d,q.sl,tp=q.tp,tr=q.tr,xi=q.xi);b['s']=k;out[k]=b
    return out
