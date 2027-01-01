"""最初の12の考え方。README.md の表のとおり。返すのは揺れで割る前の向き s[節目,7通貨](-1〜1、ドルに対する向き)"""
import numpy as np,pandas as pd,fx
from numba import njit
TZ=dict(USD='America/New_York',EUR='Europe/Berlin',JPY='Asia/Tokyo',GBP='Europe/London',AUD='Australia/Sydney',CAD='America/Toronto',CHF='Europe/Zurich',NZD='Pacific/Auckland')
def hm(B,tz): t=B.utc.tz_convert(tz);return (t.hour*60+t.minute).values,t.dayofweek.values
def rank(v):
    """v[…,8] (ドルが先頭)を、-1〜1 の順位にし、ドルに対する向きへ"""
    r=np.argsort(np.argsort(v,1),1)/3.5-1;r=np.where(np.isnan(v).any(1)[:,None],np.nan,r);return r[:,1:]
def w8(x): return np.c_[np.zeros(len(x)),x]
def A(B):
    o=[]
    for c in ['USD']+fx.CUR: m,d=hm(B,TZ[c]);o.append(-((m>=480)&(m<1020)&(d<5)).astype(float))
    return np.stack(o[1:],1)-o[0][:,None]
def B_(B): D=B.D;return B.daily(np.mean([np.sign((D-D.shift(k)).values) for k in(20,60,120,250)],0))
@njit(cache=True)
def chan(x,hi,lo):
    o=np.zeros(len(x));p=0.
    for i in range(len(x)):
        if np.isnan(hi[i]): o[i]=0;continue
        m=(hi[i]+lo[i])/2
        if x[i]>hi[i]: p=1.
        elif x[i]<lo[i]: p=-1.
        elif p*(x[i]-m)<0: p=0.
        o[i]=p
    return o
def C(B):
    o=np.zeros_like(B.X)
    for k in(5,10,20,40):
        H,L=[],[]
        for j in range(7):
            d=(pd.to_datetime(B.t[j]*60000,unit='ms',utc=True).tz_convert('America/New_York')+pd.Timedelta(hours=7)).tz_localize(None).normalize();g=pd.Series(B.c[j],index=d).groupby(level=0);H.append(g.max());L.append(g.min())
        h,l=[pd.concat(q,axis=1).reindex(B.D.index) for q in(H,L)];h,l=B.daily(h.rolling(k).max().values),B.daily(l.rolling(k).min().values)
        for j in range(7): o[:,j]+=chan(B.X[:,j],h[:,j],l[:,j])/4
    return o
def D(B): d=B.D;return B.daily(np.mean([rank(w8((d-d.shift(k)).values)) for k in(20,60,120)],0))
def E(B):
    S=dict(EUR='DEXUSEU',JPY='DEXJPUS',GBP='DEXUSUK',AUD='DEXUSAL',CAD='DEXCAUS',CHF='DEXSZUS',NZD='DEXUSNZ');o=[]
    for c in fx.CUR: t,v=fx.fred(S[c],8);v=np.log(v)*(-1 if c in('JPY','CAD','CHF') else 1);y=5*365*86400000;o.append(fx.asof(t,v,B.ms)-fx.asof(t,v,B.ms-y))
    return -rank(w8(np.stack(o,1)))*day(B)
def day(B): return 1.
def F(B): return rank(B.rate)
@njit(cache=True)
def rev(z):
    o=np.zeros(len(z));p=0.
    for i in range(len(z)):
        if np.isnan(z[i]): p=0.
        elif z[i]>2: p=-1.
        elif z[i]<-2: p=1.
        elif p*z[i]>0: p=0.
        o[i]=p
    return o
def G(B):
    o=np.zeros_like(B.X)
    for a,b in(('EUR','GBP'),('AUD','NZD'),('EUR','CHF'),('AUD','CAD')):
        i,j=fx.CUR.index(a),fx.CUR.index(b);d=B.D[a]-B.D[b]
        for k in(20,60): m,v=B.daily(np.c_[d.rolling(k).mean(),d.rolling(k).std()]).T;p=rev((B.X[:,i]-B.X[:,j]-m)/v)/4;o[:,i]+=p;o[:,j]-=p
    return o
def H_(B): d=B.D;return B.daily(-np.mean([rank(w8((d-d.shift(k)).values)) for k in(1,3,5)],0))
def I(B): m,d=hm(B,'Asia/Tokyo');o=np.zeros_like(B.X);o[:,1]=np.where(d<5,-1.*((m>=480)&(m<600))+1.*((m>=600)&(m<720)),0);return o
def hold(B,tz,a,b,e):
    """現地時刻 a→b の動き。b から e まで持つ向き"""
    m,d=hm(B,tz);o=np.zeros_like(B.X);loc=B.utc.tz_convert(tz);k=pd.Series(np.arange(len(m)));ymd=loc.year.values*10000+loc.month.values*100+loc.day.values;st=pd.Series(np.where(m==b)[0],index=ymd[m==b]);sa=pd.Series(np.where(m==a)[0],index=ymd[m==a])
    q=(m>=b)&(m<e)&(d<5);i1=st.reindex(ymd[q]).values;i0=sa.reindex(ymd[q]).values;ok=~(np.isnan(i1)|np.isnan(i0));r=np.zeros((q.sum(),7));r[ok]=np.sign(B.X[i1[ok].astype(int)]-B.X[i0[ok].astype(int)]);o[q]=r;return o
def J(B): return -hold(B,'Europe/London',810,960,1080)
def K(B):
    m,d=hm(B,'America/New_York');prev=B.daily(B.D.values);i=np.where((m==600)&(d<5))[0];o=np.zeros_like(B.X)
    last=np.maximum.accumulate(np.where((m==600)&(d<5),np.arange(len(m)),-1));q=(m>=600)&(m<960)&(d<5)&(last>=0);q&=B.nyd==B.nyd[np.maximum(last,0)];o[q]=np.sign(B.X[last[q]]-prev[last[q]]);return o
def L(B):
    t,v=fx.fred('NASDAQCOM',0);r=np.full(len(v),np.nan);r[22:]=np.sign(v[20:-2]-v[:-22]);u=fx.asof(t,r,B.ms-22*3600000);z=np.array([0,-1,0,1,1,-1,1.]);return np.nan_to_num(u)[:,None]*z
ALL=dict(A=A,B=B_,C=C,D=D,E=E,F=F,G=G,H=H_,I=I,J=J,K=K,L=L)
NAME=dict(A='自国の昼は安い',B='数か月の流れ',C='範囲の抜け',D='強い通貨を買う',E='割高の戻り',F='金利差',G='近い国の戻り',H='数日の行き過ぎ',I='東京の仲値',J='ロンドン値決めの反動',K='1日の中の続き',L='株の気分')
def size(B,s,h=.25):
    """揺れで割り、幅0.25(1単位に対する割合)で小さい増減を省く"""
    u=.01/B.vol;w=np.nan_to_num(s)*np.nan_to_num(u);return fx.band(w,np.nan_to_num(u)*h)
