from eng import *
def signals(A):
    D=A.D; g=pd.DataFrame(dict(day=A.day,m=A.m,h=A.h,l=A.l))
    tm=lambda day,m: np.searchsorted(A.t,np.datetime64(day+pd.Timedelta(minutes=m)).astype(A.t.dtype))
    q=g[(g.m>=60)&(g.m<480)].groupby('day'); R=pd.DataFrame(dict(h=q.h.max(),l=q.l.min()))
    pc=D.c.shift();H=D.h.shift();L=D.l.shift();m5=np.sign(pc-pc.shift(5)); out=[]
    for day in D.index[D.atr.notna()]:
        a=D.atr[day]
        for T in range(840,1051,30):
            i=tm(day,T)
            if i>=len(A.t) or A.day[i]!=day.to_datetime64() or A.m[i]>T+5: continue
            mv=(A.c[i-1]-pc[day])/a
            if abs(mv)>.6: out.append(('C1',i,int(np.sign(mv)),.7*a,0,tm(day,1410))); break
        i0,i1=tm(day,130),tm(day,1200);c=A.c[i0:i1];k=np.flatnonzero((c>H[day])|(c<L[day]))
        if len(k):
            i=i0+k[0];dd=1 if A.c[i]>H[day] else -1
            if dd==m5[day]: out.append(('C3',i+1,dd,a,0,tm(day,1410)))
        if day in R.index:
            i0,i1=tm(day,480),tm(day,960);c=A.c[i0:i1];k=np.flatnonzero((c>R.h[day])|(c<R.l[day]))
            if len(k): i=i0+k[0]; out.append(('C4',i+1,1 if A.c[i]>R.h[day] else -1,.5*a,0,tm(day,1430)))
    h1=A.d.set_index('srv').resample('1h').agg({'h':'max','l':'min','c':'last'}).dropna(); a1=(h1.h-h1.l).rolling(120).mean()
    hi=h1.h.rolling(120).max().shift();lo=h1.l.rolling(120).min().shift();s=np.where(h1.c>hi,1,np.where(h1.c<lo,-1,0));k=(s!=0)&a1.notna().values
    ei=A.at(h1.index[k]+pd.Timedelta('1h'))
    for i,dd,a in zip(ei,s[k],a1[k]):
        out.append(('C2',i,dd,5*a,10*a,10**9))
        if dd>0: out.append(('C2L',i,dd,5*a,10*a,10**9))
    e=pd.DataFrame(out,columns=['s','ei','d','sl','tr','xi']); return e[e.ei<len(A.t)-1].sort_values('ei').reset_index(drop=True)
if __name__=='__main__':
    import sys
    A=Data(sys.argv[1]+' 23:59'); e=signals(A)
    for s,q in e.groupby('s'): st(A.bt(q.ei,q.d,q.sl,tr=q.tr,xi=q.xi),s)
