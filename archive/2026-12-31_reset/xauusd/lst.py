"""PREREG_LIST.md の27ロジック。gen(A) は {名前: DataFrame(ei,d,sl,tp,xs)}。xs は提示の決済種別。"""
from newsig import *
from events import events,blocked
from sig import signals
ema=lambda x,n:x.ewm(span=n,adjust=False,min_periods=n).mean()
wil=lambda x,n:x.ewm(alpha=1/n,adjust=False,min_periods=n).mean()
def bars(A,tf):
    s=A.d.set_index('srv');b=s.resample(tf).agg({'o':'first','h':'max','l':'min','c':'last','v':'sum'}).dropna();pc=b.c.shift()
    b['atr']=wil(np.maximum(b.h,pc)-np.minimum(b.l,pc),14);x=b.c.diff();b['rsi']=100-100/(1+wil(x.clip(lower=0),14)/wil(-x.clip(upper=0),14))
    m=ema(b.c,12)-ema(b.c,26);b['mh']=m-ema(m,9);b['end']=b.index+pd.Timedelta(tf);b['ei']=A.at(b.end);return b
def piv(b,k):
    """確定した高値・安値(k本後に判明)の直近2つ"""
    w=2*k+1;ph=b.h.shift(k).where(b.h.shift(k)==b.h.rolling(w).max());pl=b.l.shift(k).where(b.l.shift(k)==b.l.rolling(w).min())
    f=lambda p:(p.ffill(),p.dropna().shift().reindex(p.index).ffill());return f(ph)+f(pl)+(ph,pl)
def up(b,big,cols):  # 上位足の確定値だけを下位足へ
    q=big[cols].copy();q.index=big.end;return q.reindex(b.end,method='ffill').set_axis(b.index)
@njit(cache=True)
def _st(h,l,c,a,m):
    n=len(c);d=np.zeros(n);u=0.;w=0.
    for i in range(1,n):
        if not a[i]>0: continue
        x=(h[i]+l[i])/2;U=x+m*a[i];L=x-m*a[i]
        if d[i-1]==0: d[i]=1;u=U;w=L;continue
        u=U if U<u or c[i-1]>u else u;w=L if L>w or c[i-1]<w else w
        d[i]=1 if c[i]>u else -1 if c[i]<w else d[i-1]
    return d
@njit(cache=True)
def _sar(h,l,s,mx):
    n=len(h);d=np.ones(n);p=l[0];e=h[0];a=s
    for i in range(1,n):
        p=p+a*(e-p);k=d[i-1]
        if k>0:
            p=min(p,l[i-1],l[max(i-2,0)])
            if l[i]<p: d[i]=-1;p=e;e=l[i];a=s
            else:
                d[i]=1
                if h[i]>e: e=h[i];a=min(a+s,mx)
        else:
            p=max(p,h[i-1],h[max(i-2,0)])
            if h[i]>p: d[i]=1;p=e;e=h[i];a=s
            else:
                d[i]=-1
                if l[i]<e: e=l[i];a=min(a+s,mx)
    return d
def gen27(A):
    M5,M15,H1,H4,D1=[bars(A,t) for t in('5min','15min','1h','4h','1D')];O={}
    hh=lambda b,n:b.h.rolling(n).max();ll=lambda b,n:b.l.rolling(n).min()
    def put(k,b,B,Z,slb,slz,xs,tp=None):
        """B/Z: 買い/売りの真偽, slb/slz: 損切り価格, tp: 利確価格(買い,売り)"""
        B=B.fillna(False).astype(bool);Z=Z.fillna(False).astype(bool);d=np.where(B&~Z,1,np.where(Z&~B,-1,0));p=np.where(d>0,slb,slz).astype(float);ok=(d!=0)&np.isfinite(p)&b.atr.notna().values&(b.ei.values<len(A.t)-1)
        q=pd.DataFrame(dict(ei=b.ei.values,d=d,p=p,atr=b.atr.values,tpx=np.where(d>0,tp[0],tp[1]) if tp else np.nan))[ok];e=A.o[q.ei];q['sl']=np.maximum(q.d*(e-q.p),.25*q.atr)
        q['tp']=q.d*(q.tpx-e);q['xs']=xs;q=q[(q.d*(e-q.p)>0)&((q.tp>.4)|q.tpx.isna())];O[k]=q.drop_duplicates('ei').reset_index(drop=True)
    T={'M15':M15,'H1':H1,'H4':H4}
    for t in('H1','M15'):
        b=T[t];e20,e50=ema(b.c,20),ema(b.c,50);put('1'+t,b,(e20>e50)&b.rsi.between(50,70)&(b.mh>0),(e20<e50)&b.rsi.between(30,50)&(b.mh<0),b.c-2*b.atr,b.c+2*b.atr,'2R')
        e=ema(b.c,190);dy=b.index.normalize();H=A.D.h.shift().reindex(dy).values;L=A.D.l.shift().reindex(dy).values
        put('8'+t,b,(b.c>H)&(b.c.shift()<=H)&(b.c>e)&b.rsi.between(50,70),(b.c<L)&(b.c.shift()>=L)&(b.c<e)&b.rsi.between(30,50),b.l,b.h,'?')
        e=ema(b.c,21);put('9'+t,b,(b.c>e)&(e>e.shift(3))&((b.l<=e).rolling(5).max()>0)&(b.mh>0)&(b.mh.shift()<=0),(b.c<e)&(e<e.shift(3))&((b.h>=e).rolling(5).max()>0)&(b.mh<0)&(b.mh.shift()>=0),ll(b,10),hh(b,10),'2R')
        m=b.c.rolling(20).mean();s=b.c.rolling(20).std(ddof=0);U,L=m+2*s,m-2*s;w=(U-L)/m;sq=(w<=w.rolling(120).quantile(.2)).rolling(5).max()>0;f=ema(b.c,9)-ema(b.c,21)
        put('12'+t,b,sq&(b.c>U)&(f>0),sq&(b.c<L)&(f<0),L,U,'?')
        r=b.rsi.rolling(2);put('13'+t,b,(b.c.shift()<L.shift())&(b.c>L)&(r.min()<30),(b.c.shift()>U.shift())&(b.c<U)&(r.max()>70),b.l,b.h,'TP',(m,m))
    b=H1;e=ema(b.c,10);bull=b.c>b.o
    for x,g in(('a',b.mh>0),('b',b.mh>b.mh.shift())):
        put('2'+x,b,bull&(b.c>e)&g,(b.c<b.o)&(b.c<e)&~g,b.c-3*b.atr,b.c+3*b.atr,'X2');O['2'+x].attrs['x']=(b.ei[(b.c<b.o)&~g].values,b.ei[bull&g].values)
    # 3 水準(H1の前後12本、直近20日)
    ph,pl=piv(H1,12)[4:];LV=[(H1.end.iloc[i],v) for p in(ph,pl) for i,v in zip(np.flatnonzero(p.notna()),p.dropna())];lt=np.array([x[0] for x in LV],'datetime64[ns]');lv=np.array([x[1] for x in LV]);b=M15
    a=b.h.values,b.l.values,b.c.values,b.o.values;pc=b.c.shift().values;te=b.index.values.astype('datetime64[ns]');Bp=np.full(len(b),np.nan);Zp=Bp.copy()
    for i in range(1,len(b)):
        v=lv[(lt<=te[i])&(lt>te[i]-np.timedelta64(20,'D'))]
        if a[2][i]>a[3][i]:
            q=v[(v>=a[1][i])&(v<a[2][i])&(v<pc[i])]
            if len(q): Bp[i]=q.min()
        else:
            q=v[(v<=a[0][i])&(v>a[2][i])&(v>pc[i])]
            if len(q): Zp[i]=q.max()
    for x,s in(('a',10),('b',15)): put('3'+x,b,pd.Series(np.isfinite(Bp),b.index),pd.Series(np.isfinite(Zp),b.index),Bp-s,Zp+s,'2R')
    # 4, 23 時間帯レンジ
    def ses(k,b,r0,r1,x1,lo=0,hi=1e9,sl='mid'):
        m=(b.index.hour*60+b.index.minute).values;dy=pd.Series(b.index.normalize(),b.index);w=(m>=r0)&(m<r1);H=dy.map(b.h[w].groupby(dy[w]).max());L=dy.map(b.l[w].groupby(dy[w]).min());ok=(m>=r1)&(m<x1)&((H-L)>=lo)&((H-L)<=hi)
        B=ok&(b.c>H);Z=ok&(b.c<L);f=(B|Z).groupby(dy).cumsum()==1;a15=M15.atr.reindex(b.index,method='ffill').shift(3) if sl=='atr' else 0
        put(k,b,B&f,Z&f,(H+L)/2 if sl=='mid' else b.c-a15,(H+L)/2 if sl=='mid' else b.c+a15,'?')
    ses('4',M5,990,1005,1110,sl='atr');ses('23a',M15,60,600,900,3,6);ses('23b',M15,60,600,900)
    b=M15;pr=(b.h>hh(b,20).shift()).rolling(8).max()>0;va=b.v.groupby(b.index.time).transform(lambda x:x.rolling(20).mean().shift());put('5',b,pd.Series(False,b.index),pr&(b.c<ll(b,8).shift())&(b.v>1.5*va),b.l,hh(b,9),'?')
    def struct(b,k): h1,h0,l1,l0=piv(b,k)[:4];return pd.DataFrame(dict(u=(h1>h0)&(l1>l0),n=(h1<h0)&(l1<l0),end=b.end))
    b=H1;s=up(b,struct(H4,3),['u','n']);e=ema(b.c,20);put('6',b,(s.u==True)&(b.c>e)&(b.c.shift()<=e.shift()),(s.n==True)&(b.c<e)&(b.c.shift()>=e.shift()),ll(b,10),hh(b,10),'TR')
    H,L=hh(b,48).shift(),ll(b,48).shift();w=H-L;ok=w<=8*b.atr;put('7',b,ok&(b.c<L+.1*w)&(b.rsi<30),ok&(b.c>H-.1*w)&(b.rsi>70),np.minimum(L,b.l)-.5*b.atr,np.maximum(H,b.h)+.5*b.atr,'2R')
    b=H4;e50,e200=ema(b.c,50),ema(b.c,200);x=np.sign(e50-e200);put('10',b,(x>0)&(x.shift()<0)&(b.c>e50),(x<0)&(x.shift()>0)&(b.c<e50),ll(b,20),hh(b,20),'2R')
    zn=(b.c.shift()<np.maximum(e50,e200).shift())&(b.c.shift()>np.minimum(e50,e200).shift());put('14',b,zn&(x>0)&(b.c>hh(b,5).shift()),zn&(x<0)&(b.c<ll(b,5).shift()),ll(b,5),hh(b,5),'TR')
    put('22',b,(x>0)&(b.l<=e50+.25*b.atr)&(b.c>e50)&(b.c>b.o),(x<0)&(b.h>=e50-.25*b.atr)&(b.c<e50)&(b.c<b.o),ll(b,10),hh(b,10),'TR')
    b=M5;dy=b.index.normalize();tp=(b.h+b.l+b.c)/3;vw=(tp*b.v).groupby(dy).cumsum()/b.v.groupby(dy).cumsum();mo=np.where((b.o<vw)&(b.c>vw),1,np.where((b.o>vw)&(b.c<vw),-1,0));hr=b.index.hour;B=np.full(len(b),np.nan);Z=B.copy();o,h,l,c,v=[x.values for x in(b.o,b.h,b.l,b.c,vw)]
    for i in np.flatnonzero(mo[:-5]):
        if not(10<=hr[i]<20): continue
        j=i+1
        if mo[i]>0 and l[j]>v[j]:
            for q in range(j+1,j+4):
                if c[q]>h[j]: B[q]=l[i];break
        if mo[i]<0 and h[j]<v[j]:
            for q in range(j+1,j+4):
                if c[q]<l[j]: Z[q]=h[i];break
    put('11',b,pd.Series(np.isfinite(B),b.index),pd.Series(np.isfinite(Z),b.index),B,Z,'3R')
    b=M15;s=pd.Series(_st(b.h.values,b.l.values,b.c.values,wil(np.maximum(b.h,b.c.shift())-np.minimum(b.l,b.c.shift()),10).fillna(0).values,3.),b.index);e=ema(b.c,200);put('15',b,(s>0)&(s.shift()<0)&(b.c>e),(s<0)&(s.shift()>0)&(b.c<e),b.c-3*b.atr,b.c+3*b.atr,'X');O['15'].attrs['x']=(b.ei[(s<0)&(s.shift()>0)].values,b.ei[(s>0)&(s.shift()<0)].values)
    for t in('H1','H4'):
        b=T[t];md=lambda n:(hh(b,n)+ll(b,n))/2;K=md(26);sa=((md(9)+K)/2).shift(26);sb=md(52).shift(26);put('16'+t,b,(b.c>K)&(b.c.shift()<=K.shift())&(b.c>np.maximum(sa,sb)),(b.c<K)&(b.c.shift()>=K.shift())&(b.c<np.minimum(sa,sb)),K-b.atr,K+b.atr,'?')
        m=ema(b.c,40);e=ema(b.c,200);U,L=m+2*b.atr,m-2*b.atr;put('18'+t,b,(b.c>U)&(b.c.shift()<=U.shift())&(b.c>e),(b.c<L)&(b.c.shift()>=L.shift())&(b.c<e),b.c-2*b.atr,b.c+2*b.atr,'2R')
    b=D1;put('17',b,b.c>hh(b,20).shift(),b.c<ll(b,20).shift(),b.c-2*b.atr,b.c+2*b.atr,'?')
    b=H1;s=pd.Series(_sar(b.h.values,b.l.values,.02,.2),b.index);q=struct(b,3);put('19',b,(s>0)&(s.shift()<0)&q.u,(s<0)&(s.shift()>0)&q.n,b.c-3*b.atr,b.c+3*b.atr,'X');O['19'].attrs['x']=(b.ei[(s<0)&(s.shift()>0)].values,b.ei[(s>0)&(s.shift()<0)].values)
    g=H4.assign(t=np.sign(ema(H4.c,10)-ema(H4.c,50)),k=(H4.atr>H4.atr.rolling(50).mean()).astype(float));g=up(b,g,['t','k']);x=ema(b.c,10)-ema(b.c,50);ok=(g.k==1)&(b.index.hour>=9)&(b.index.hour<21);put('20',b,ok&(g.t>0)&(x>0)&b.rsi.between(52,65),ok&(g.t<0)&(x<0)&b.rsi.between(35,48),b.c-2*b.atr,b.c+2*b.atr,'?')
    b=M15;e20,e50=ema(b.c,20),ema(b.c,50);I=lambda s:((s*(b.c-b.o)>1.5*b.atr.shift()).rolling(10).max()>0);put('21',b,(e20>e50)&I(1)&((b.l<=e20).rolling(5).max()>0)&(b.c>e20)&(b.c>b.h.shift()),(e20<e50)&I(-1)&((b.h>=e20).rolling(5).max()>0)&(b.c<e20)&(b.c<b.l.shift()),ll(b,5),hh(b,5),'2R')
    # 24
    b=H1;o,h,l,c,a=[b[x].values for x in('o','h','l','c','atr')];n=len(b);B=np.full(n,np.nan);Z=B.copy();act=[]
    for i in range(20,n):
        keep=[]
        for(d,lo,hi,t) in act:
            if i-t>50: continue
            if d>0 and l[i]<=hi:
                if c[i]>hi and c[i]>o[i]: B[i]=lo-.2
                continue
            if d<0 and h[i]>=lo:
                if c[i]<lo and c[i]<o[i]: Z[i]=hi+.2
                continue
            keep.append((d,lo,hi,t))
        act=keep;j=i-3
        for d in(1,-1):
            if d*(c[i]-c[j])>2*a[j] and d*(c[j]-o[j])<0: act.append((d,l[j],h[j],i))
    put('24',b,pd.Series(np.isfinite(B),b.index),pd.Series(np.isfinite(Z),b.index),B,Z,'2R')
    r=H1.assign(H=hh(H1,48),L=ll(H1,48));b=M15;r=up(b,r,['H','L']);r=r.shift();put('25',b,(b.l<r.L)&(b.c>r.L)&(b.c.shift()>=r.L.shift()),(b.h>r.H)&(b.c<r.H)&(b.c.shift()<=r.H.shift()),b.l-1.5,b.h+1.5,'TP',(r.H,r.L))
    # 26
    b=H1;X=pd.concat([b.c.diff(k)/b.atr/k**.5 for k in(1,4,8,24,120)]+[(b.rsi-50)/20,b.mh/b.atr,b.atr/b.atr.rolling(120).mean()-1,np.sin(b.index.hour.to_series(index=b.index)/24*2*np.pi),np.cos(b.index.hour.to_series(index=b.index)/24*2*np.pi)],axis=1).clip(-5,5).values;y=(b.c.shift(-8)>b.c).values.astype(float);P=np.full(n,np.nan);gd=np.isfinite(X).all(1)
    for q in pd.date_range('2024-01-01','2025-10-01',freq='QS'):
        tr=np.flatnonzero((b.index<q)&gd)[:-8];te=(b.index>=q)&(b.index<q+pd.offsets.QuarterBegin(startingMonth=1))&gd;F=np.c_[np.ones(len(tr)),X[tr]];w=np.zeros(F.shape[1])
        for _ in range(12): p=1/(1+np.exp(-F@w));w+=np.linalg.solve((F*(p*(1-p))[:,None]).T@F+10*np.eye(len(w)),F.T@(y[tr]-p)-10*w)
        P[te]=1/(1+np.exp(-np.c_[np.ones(te.sum()),X[te]]@w))
    P=pd.Series(P,b.index);put('26',b,P>.55,P<.45,b.c-2*b.atr,b.c+2*b.atr,'?')
    # 27 直近に確定した安値→高値の波
    h1,_,l1,_,ph,pl=piv(b,10);ix=pd.Series(np.arange(n),b.index);ih=ix.where(ph.notna()).ffill();il=ix.where(pl.notna()).ffill();w=h1-l1;ok=w>=5*b.atr
    lv=lambda f:(h1-f*w,l1+f*w);r3,r6=lv(.382),lv(.618);put('27',b,ok&(ih>il)&(b.l<=r3[0])&(b.c>=r6[0])&(b.c<h1)&(b.c>b.h.shift()),ok&(il>ih)&(b.h>=r3[1])&(b.c<=r6[1])&(b.c>l1)&(b.c<b.l.shift()),r6[0]-.5*b.atr,r6[1]+.5*b.atr,'TP',(l1+1.272*w,h1-1.272*w))
    return O
BIG=10**9
def exits(A,k,q,kind):
    """決済5種+提示。戻り値は bt の結果、または None"""
    n=len(q);xi=np.full(n,BIG);tp=np.zeros(n);tr=np.zeros(n);q=q.copy()
    if kind=='提示':
        kind=q['xs'].iloc[0]
        if kind=='?': return None
    if kind in('2R','3R','1.5R'): tp=float(kind[:-1])*q.sl.values
    elif kind=='TP': tp=q.tp.values
    elif kind=='TR': tr=3*q.atr.values
    elif kind=='時刻':
        d=pd.DatetimeIndex(A.t[q.ei]).normalize();xi=A.at(d+pd.Timedelta(minutes=1410));ok=xi>q.ei.values+5;q,xi,tp,tr=q[ok],xi[ok],tp[ok],tr[ok]
    elif kind in('X','X2','反対'):
        sb,sz=q.ei[q.d<0].values,q.ei[q.d>0].values
        if kind!='反対': sb,sz=q.attrs['x']
        f=lambda s,e:np.r_[s,BIG][np.searchsorted(s,e,side='right')];xi=np.where(q.d>0,f(np.sort(sb),q.ei.values),f(np.sort(sz),q.ei.values))
    if kind=='1日2回': pass
    return A.bt(q.ei,q.d,q.sl,tp=tp,tr=tr,xi=xi)
def cap2(A,q,b): # 3: 1日2回まで
    return b[b.groupby(pd.DatetimeIndex(b.t).normalize()).cumcount()<2]
