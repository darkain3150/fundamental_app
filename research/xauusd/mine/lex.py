"""114巡目の部品集。提供された一覧(words.md)の考え方を、終わった足だけから式にする。数値は各指標の一般的な既定値で、Claude が置いた(成績で調整しない)。
ev: 名前 → (分類, 上向きの出来事, 下向きの出来事)  st: 名前 → (分類, 状態)  ex: 名前 → (買いを閉じる, 売りを閉じる)
足: 30分・2時間・4時間・1日(ニューヨーク17時区切り)。上の足の値は、その足が終わった後の最初の節目から使う。"""
import numpy as np,pandas as pd
from numba import njit
S=pd.Series
ema=lambda s,n:s.ewm(span=n,adjust=False,min_periods=n).mean()
rma=lambda s,n:s.ewm(alpha=1/n,adjust=False,min_periods=n).mean()
sma=lambda s,n:s.rolling(n).mean()
def wma(s,n): w=np.arange(1,n+1.);v=s.values;o=np.full(len(v),np.nan);o[n-1:]=np.convolve(v,w[::-1],'valid')/w.sum();return S(o)
up=lambda a,b:(a>b)&(a.shift()<=(b.shift() if hasattr(b,'shift') else b))
dn=lambda a,b:(a<b)&(a.shift()>=(b.shift() if hasattr(b,'shift') else b))
on=lambda c:S(c).fillna(False).astype(bool)&~S(c).fillna(False).astype(bool).shift(fill_value=False)
@njit(cache=True)
def psar(h,l):
    n=len(h);d=np.ones(n);s=l[0];e=h[0];a=.02;p=1.
    for i in range(1,n):
        s+=a*(e-s)
        if p>0:
            if l[i]<s: p=-1.;s=e;e=l[i];a=.02
            elif h[i]>e: e=h[i];a=min(a+.02,.2)
        else:
            if h[i]>s: p=1.;s=e;e=h[i];a=.02
            elif l[i]<e: e=l[i];a=min(a+.02,.2)
        d[i]=p
    return d
@njit(cache=True)
def strend(h,l,c,atr,m):
    n=len(c);d=np.ones(n);u=v=np.nan;p=1.
    for i in range(1,n):
        if not atr[i]==atr[i]: continue
        md=(h[i]+l[i])/2;nu=md+m*atr[i];nv=md-m*atr[i]
        u=nu if not u==u or nu<u or c[i-1]>u else u
        v=nv if not v==v or nv>v or c[i-1]<v else v
        if p>0 and c[i]<v: p=-1.;u=nu
        elif p<0 and c[i]>u: p=1.;v=nv
        d[i]=p
    return d
@njit(cache=True)
def kama(c,er):
    o=np.full(len(c),np.nan);k=c[0]
    for i in range(len(c)):
        if er[i]==er[i]: k+=(er[i]*(2/3-2/31)+2/31)**2*(c[i]-k);o[i]=k
        else: k=c[i]
    return o
@njit(cache=True)
def brick(c,w,rev):
    """値段が w 進むごとの足(練行足)。rev: 向きを変えるのに要る段数。戻り: 向き"""
    o=np.zeros(len(c));b=c[0];d=0.
    for i in range(len(c)):
        u=w[i]
        if u==u and u>0:
            if c[i]-b>=u*(rev if d<0 else 1): b=c[i];d=1.
            elif b-c[i]>=u*(rev if d>0 else 1): b=c[i];d=-1.
        o[i]=d
    return o
@njit(cache=True)
def line3(c):
    o=np.zeros(len(c));L=np.full(3,c[0]);d=0.
    for i in range(len(c)):
        if c[i]>L.max(): L[0]=L[1];L[1]=L[2];L[2]=c[i];d=1.
        elif c[i]<L.min(): L[0]=L[1];L[1]=L[2];L[2]=c[i];d=-1.
        o[i]=d
    return o
@njit(cache=True)
def cusum(r,sd,k):
    o=np.zeros(len(r));a=b=0.
    for i in range(len(r)):
        if not(r[i]==r[i] and sd[i]==sd[i] and sd[i]>0): continue
        z=r[i]/sd[i];a=max(0.,a+z-.25);b=max(0.,b-z-.25)
        if a>k: o[i]=1;a=b=0.
        elif b>k: o[i]=-1;a=b=0.
    return o
@njit(cache=True)
def kalman(c,q):
    """位置と速さの2つの状態。戻り: 速さ"""
    o=np.zeros(len(c));x=c[0];v=0.;a=b=d=1.
    for i in range(1,len(c)):
        x+=v;a+=2*b+d+q;b+=d;d+=q*.01;s=a+1;k1,k2=a/s,b/s;e=c[i]-x;x+=k1*e;v+=k2*e;d-=k2*b;b-=k1*b;a-=k1*a;o[i]=v
    return o
@njit(cache=True)
def swings(h,l,k):
    """両側 k 本の高値・安値を、k 本後に確定させ、交互に並べる。戻り: 直近8つの値段・時刻、最後の種類、新しく確定したか"""
    n=len(h);P=np.full((n,8),np.nan);A=np.full((n,8),-1.);t=np.zeros(n);f=np.zeros(n);p=np.full(8,np.nan);a=np.full(8,-1.);d=0.
    for i in range(n):
        j=i-k
        if j>=k:
            H=h[j]==h[j-k:i+1].max();L=l[j]==l[j-k:i+1].min()
            for g,z,w in((H,h[j],1.),(L,l[j],-1.)):
                if not g: continue
                if d==w:
                    if (z-p[0])*w>0: p[0]=z;a[0]=j;f[i]=w
                else: p[1:]=p[:-1].copy();a[1:]=a[:-1].copy();p[0]=z;a[0]=j;d=w;f[i]=w
        P[i]=p;A[i]=a;t[i]=d
    return P,A,t,f
@njit(cache=True)
def zone(mk,lo,hi,h,l,c,life):
    """作られた帯に戻り、外で終われば +1(守られた)、向こう側で終われば -1(破られた)。帯ごとに最初の1回。mk: +1=買いの帯、-1=売りの帯"""
    n=len(c);o=np.zeros(n);r=np.zeros(n)
    for s in(1.,-1.):
        a=b=0.;t=-1
        for i in range(n):
            if t>=0:
                if (c[i]-(a if s>0 else b))*s<0: r[i]=-s;t=-1
                elif (l[i]<=b if s>0 else h[i]>=a): o[i]=s;t=-1 if (c[i]-(b if s>0 else a))*s>0 else t
                elif i-t>life: t=-1
            if mk[i]==s: a,b,t=lo[i],hi[i],i
    return o,r
@njit(cache=True)
def entropy(x,n):
    o=np.full(len(x),np.nan)
    c=np.zeros(6)
    for i in range(n+2,len(x)):
        c[:]=0
        for j in range(i-n,i):
            a,b,d=x[j-1],x[j],x[j+1];q=0 if a<b<d else 1 if a<d<=b else 2 if d<=a<b else 3 if b<=a<d else 4 if b<d<=a else 5;c[q]+=1
        s=0.
        for v in c:
            if v>0: s-=v/n*np.log(v/n)
        o[i]=s/np.log(6.)
    return o
def frame(X,m):
    """m: 1,4,8 = 30分の何本分、46 = 1日。戻り: 足の表と、使い始める節目"""
    i=np.arange(len(X));g=X.sid.values if m==46 else (X.ms.values-1)//(m*1800000);e=np.r_[np.flatnonzero(g[1:]!=g[:-1]),len(X)-1];s=np.r_[0,e[:-1]+1]
    B=pd.DataFrame(dict(o=X.o.values[s],h=np.maximum.reduceat(X.h.values,s),l=np.minimum.reduceat(X.l.values,s),c=X.x.values[e]));B['o']=B.o.fillna(B.c)
    j=np.where((X.ms.values[e]%(m*1800000)==0)&(m!=46),e,e+1);return B,j                       # 途中で休場になった足は、次の節目で終わりと分かる
def lib(B):
    """1つの足の系列に対する考え方の一覧"""
    E={};Z={};Q={};o,h,l,c=B.o,B.h,B.l,B.c;r=c.diff();tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1);at=rma(tr,14);rg=(h-l).replace(0,np.nan);bd=(c-o)/rg;tp=(h+l+c)/3
    def ev(f,n,a,b): E[n]=(f,S(a).fillna(False).astype(bool).values,S(b).fillna(False).astype(bool).values)
    def st(f,n,a): Z[n]=(f,S(a).fillna(False).astype(bool).values)
    def ex(n,a,b): Q[n]=(S(a).fillna(False).astype(bool).values,S(b).fillna(False).astype(bool).values)
    def flip(f,n,d): d=S(d);ev(f,n,(d>0)&(d.shift()<=0),(d<0)&(d.shift()>=0))
    # ---- トレンド系
    T='トレンド系';m20,m50,m200=sma(c,20),sma(c,50),sma(c,200);e9,e21,e50=ema(c,9),ema(c,21),ema(c,50)
    ev(T,'単純平均20と50の交差',up(m20,m50),dn(m20,m50));ev(T,'指数平均9と21の交差',up(e9,e21),dn(e9,e21));ev(T,'平均200を値段が越える',up(c,m200),dn(c,m200));ev(T,'平均20を値段が越える',up(c,m20),dn(c,m20));ev(T,'平均50での押し目・戻り',(m50>m50.shift(5))&(l<=m50)&(c>m50)&(c>o),(m50<m50.shift(5))&(h>=m50)&(c<m50)&(c<o))
    hm=wma(2*wma(c,10)-wma(c,20),4);flip(T,'HMAの向き',hm.diff());er=(c-c.shift(10)).abs()/r.abs().rolling(10).sum();flip(T,'KAMAの向き',S(kama(c.values,er.values)).diff());e1=ema(c,20);e2=ema(e1,20);te=3*e1-3*e2+ema(e2,20);flip(T,'TEMAの向き',te.diff());flip(T,'ゼロラグ平均の向き',ema(c+(c-c.shift(10)),20).diff())
    G=[ema(c,n) for n in(3,5,8,10,12,15,30,35,40,45,50,60)];a=pd.concat(G[:6],axis=1);b=pd.concat(G[6:],axis=1);ev(T,'GMMAの短期群が長期群を離れる',on(a.min(axis=1)>b.max(axis=1)),on(a.max(axis=1)<b.min(axis=1)));sp=(m20-m50).abs()/at;nw=sp.rolling(20).max()<1;ev(T,'平均の収束からの拡散',nw.shift().fillna(False).astype(bool)&(c>m20+at),nw.shift().fillna(False).astype(bool)&(c<m20-at))
    md=lambda n:(h.rolling(n).max()+l.rolling(n).min())/2;tk,kj=md(9),md(26);sa=((tk+kj)/2).shift(26);sb=md(52).shift(26);ct,cb=np.maximum(sa,sb),np.minimum(sa,sb);ev(T,'一目 転換線と基準線の交差',up(tk,kj),dn(tk,kj));ev(T,'一目 雲抜け',up(c,ct),dn(c,cb));a=(tk>kj)&(c>ct)&(c>c.shift(26));b=(tk<kj)&(c<cb)&(c<c.shift(26));ev(T,'一目 三役',on(a),on(b))
    ps=S(psar(h.values,l.values));flip(T,'パラボリックSARの反転',ps);su=S(strend(h.values,l.values,c.values,at.values,3.));flip(T,'スーパートレンドの反転',su)
    pm=h.diff().where((h.diff()>-l.diff())&(h.diff()>0),0.);nm=(-l.diff()).where((-l.diff()>h.diff())&(-l.diff()>0),0.);dp,dq=100*rma(pm,14)/at,100*rma(nm,14)/at;ad=rma(100*(dp-dq).abs()/(dp+dq),14);ev(T,'DMIの交差',up(dp,dq),dn(dp,dq));a=up(ad,25.);ev(T,'ADXが25を越える',a&(dp>dq),a&(dp<dq));pk=(ad<ad.shift())&(ad.shift()>=ad.shift(2))&(ad.shift()>40);ev(T,'ADXの頭打ち(逆へ)',pk&(dp<dq),pk&(dp>dq))
    ar=(h.rolling(26).apply(np.argmax,raw=True)-l.rolling(26).apply(np.argmin,raw=True))*4;flip(T,'アルーンの交差',ar);vp=(h-l.shift()).abs().rolling(14).sum()-(l-h.shift()).abs().rolling(14).sum();flip(T,'ボルテックスの交差',vp)
    n=50;t=np.arange(n)-(n-1)/2;sl=S(np.r_[np.full(n-1,np.nan),np.convolve(c.values-c.values[0],t[::-1],'valid')/(t**2).sum()]);flip(T,'回帰直線の傾き',sl);mu=sma(c,n);vr=c.rolling(n).var(ddof=0);rs=np.sqrt((vr-sl**2*(t**2).mean()).clip(lower=0));ln=mu+sl*(n-1)/2;ev(T,'回帰チャネルの外へ',up(c,ln+2*rs),dn(c,ln-2*rs));ev(T,'回帰チャネルの外から戻る',up(c,ln-2*rs),dn(c,ln+2*rs));r2=sl**2*(t**2).mean()/vr
    flip(T,'カルマンの速さ',kalman((c/at.median()).values,.001));mc=ema(c,12)-ema(c,26);k=(mc-mc.rolling(50).min())/(mc.rolling(50).max()-mc.rolling(50).min())*100;k=ema(k,5);ev(T,'シャフの循環',up(k,25.),dn(k,75.))
    # ---- オシレーター
    O='オシレーター';g,w=rma(r.clip(lower=0),14),rma((-r).clip(lower=0),14);rsi=100-100/(1+g/w);ev(O,'RSI 30・70から戻る',up(rsi,30.),dn(rsi,70.));ev(O,'RSI 30・70へ入る',up(rsi,70.),dn(rsi,30.));ev(O,'RSI 50の交差',up(rsi,50.),dn(rsi,50.));ev(O,'RSI 40・60での押し目・戻り',up(rsi,40.)&(rsi.rolling(30).max()>70),dn(rsi,60.)&(rsi.rolling(30).min()<30))
    sk=(c-l.rolling(14).min())/(h.rolling(14).max()-l.rolling(14).min())*100;s3=sma(sk,3);sd_=sma(s3,3);ev(O,'ストキャスの端での交差',up(s3,sd_)&(s3<25),dn(s3,sd_)&(s3>75));q=(rsi-rsi.rolling(14).min())/(rsi.rolling(14).max()-rsi.rolling(14).min())*100;q=sma(q,3);ev(O,'ストキャスRSI',up(q,20.),dn(q,80.))
    sg=ema(mc,9);hs=mc-sg;ev(O,'MACDの交差',up(mc,sg),dn(mc,sg));ev(O,'MACDのゼロ線',up(mc,0.),dn(mc,0.));ev(O,'MACDヒストの折り返し',(hs>hs.shift())&(hs.shift()<hs.shift(2))&(hs<0),(hs<hs.shift())&(hs.shift()>hs.shift(2))&(hs>0))
    cci=(tp-sma(tp,20))/(.015*(tp-sma(tp,20)).abs().rolling(20).mean());ev(O,'CCI 100を越える',up(cci,100.),dn(cci,-100.));ev(O,'CCI 100から戻る',up(cci,-100.),dn(cci,100.));flip(O,'変化率12のゼロ線',c-c.shift(12));tx=ema(ema(ema(c,15),15),15).diff();flip(O,'TRIXのゼロ線',tx)
    bp=c-np.minimum(l,c.shift());uo=sum(w_*bp.rolling(n_).sum()/tr.rolling(n_).sum() for w_,n_ in((4,7),(2,14),(1,28)))/7*100;ev(O,'アルティメットの端から戻る',up(uo,35.),dn(uo,65.));ao=sma((h+l)/2,5)-sma((h+l)/2,34);flip(O,'オーサムのゼロ線',ao);flip(O,'アクセルのゼロ線',ao-sma(ao,5));du=(h.diff().clip(lower=0)).rolling(14).mean();dd=((-l.diff()).clip(lower=0)).rolling(14).mean();de=du/(du+dd);ev(O,'デマーカー',up(de,.3),dn(de,.7))
    ts=ema(ema(r,25),13)/ema(ema(r.abs(),25),13);flip(O,'TSIのゼロ線',ts);su_,sd2=r.clip(lower=0).rolling(14).sum(),(-r).clip(lower=0).rolling(14).sum();cm=(su_-sd2)/(su_+sd2);ev(O,'CMOの端から戻る',up(cm,-.5),dn(cm,.5));r2_=100-100/(1+rma(r.clip(lower=0),2)/rma((-r).clip(lower=0),2));ev(O,'RSI2の極端(逆へ)',(r2_<5)&(c>m200),(r2_>95)&(c<m200));dpo=c-sma(c,20).shift(11);flip(O,'DPOのゼロ線',dpo)
    ks=sum(w_*sma(c/c.shift(n_)-1,a_) for w_,n_,a_ in((1,10,10),(2,15,10),(3,20,10),(4,30,15)));ev(O,'KSTの交差',up(ks,sma(ks,9)),dn(ks,sma(ks,9)));rv=sma(c-o,10)/sma(h-l,10);ev(O,'RVIの交差',up(rv,sma(rv,4)),dn(rv,sma(rv,4)));v=(.66*((c-l.rolling(10).min())/(h.rolling(10).max()-l.rolling(10).min())*2-1)).clip(-.99,.99);fi=np.arctanh(ema(v.fillna(0),5));ev(O,'フィッシャー変換の折り返し',up(fi,fi.shift())&(fi<-.6),dn(fi,fi.shift())&(fi>.6))
    eb,es=h-ema(c,13),l-ema(c,13);ev(O,'エルダー線',(ema(c,13).diff()>0)&(es<0)&(es>es.shift()),(ema(c,13).diff()<0)&(eb>0)&(eb<eb.shift()));ip=S(np.where((ema(c,13).diff()>0)&(hs.diff()>0),1,np.where((ema(c,13).diff()<0)&(hs.diff()<0),-1,0)));ev(O,'インパルスの始まり',on(ip==1),on(ip==-1));cy=c-ema(c,10)-(c-ema(c,10)).ewm(span=30,adjust=False).mean();ev(O,'短い循環の折り返し',up(cy,cy.shift())&(cy<-.5*at),dn(cy,cy.shift())&(cy>.5*at))
    ll,hh=l.rolling(5).min(),h.rolling(5).max();pl,ph=l.shift(5).rolling(25).min(),h.shift(5).rolling(25).max()
    for nm_,y in(('RSI',rsi),('MACD',mc),('ストキャス',s3),('CCI',cci)):
        yl,yh,zl,zh=y.rolling(5).min(),y.rolling(5).max(),y.shift(5).rolling(25).min(),y.shift(5).rolling(25).max();ev('乖離(ダイバージェンス)',nm_+'の乖離',on((ll<pl)&(yl>zl)&(c>o)),on((hh>ph)&(yh<zh)&(c<o)))
        if nm_ in('RSI','MACD'): ev('乖離(ダイバージェンス)',nm_+'の隠れた乖離',on((ll>pl)&(yl<zl)&(c>o)),on((hh<ph)&(yh>zh)&(c<o)))
    # ---- ボラティリティ
    V='値幅';s20=c.rolling(20).std(ddof=0);bu,bl_=m20+2*s20,m20-2*s20;bw=4*s20/m20;ke=ema(tp,20);ev(V,'ボリンジャー2σの外へ',up(c,bu),dn(c,bl_));ev(V,'ボリンジャー2σの外から戻る',up(c,bl_),dn(c,bu));ev(V,'ボリンジャー3σに触れる(逆へ)',on(l<m20-3*s20),on(h>m20+3*s20));a=(c>m20+s20).rolling(5).sum()==5;b=(c<m20-s20).rolling(5).sum()==5;ev(V,'バンドウォーク',on(a),on(b))
    q=(bw.shift()<=bw.shift().rolling(120).quantile(.1));ev(V,'スクイーズからの抜け',q&up(c,bu),q&dn(c,bl_));kq=(bu<ke+1.5*at)&(bl_>ke-1.5*at);a=~kq&kq.shift(fill_value=False);mo=c-(md(20)+m20)/2;ev(V,'TTMスクイーズの解放',a&(mo>0),a&(mo<0));ev(V,'ケルトナーの外へ',up(c,ke+2*at),dn(c,ke-2*at));a=up(at/at.shift(14),1.3);ev(V,'ATRの急増',a&(c>c.shift(5)),a&(c<c.shift(5)))
    hx,lx=h.shift(),l.shift();nr=(rg.shift()<=rg.shift().rolling(7).min());ev(V,'NR7からの抜け',nr&(c>hx),nr&(c<lx));ins=(h.shift()<h.shift(2))&(l.shift()>l.shift(2));ev(V,'内側の足からの抜け',ins&(c>hx),ins&(c<lx));cl=rg>2.5*at.shift();ev(V,'値幅の山場に続く',cl&(bd>.6),cl&(bd<-.6));ev(V,'値幅の山場に逆らう',cl.shift(fill_value=False)&(bd.shift()<-.6)&(c>o),cl.shift(fill_value=False)&(bd.shift()>.6)&(c<o));vb=.5*(h.shift()-l.shift());ev(V,'前の足の値幅の半分を抜ける',c>o+vb.clip(lower=at),c<o-vb.clip(lower=at));a=h.shift().rolling(20).max();b=l.shift().rolling(20).min();ev(V,'ドンチャン20の抜け',on(c>a),on(c<b));ev(V,'ドンチャン20の中央',up(c,(a+b)/2),dn(c,(a+b)/2));a=h.shift().rolling(55).max();b=l.shift().rolling(55).min();ev(V,'ドンチャン55の抜け',on(c>a),on(c<b))
    # ---- ローソク足
    K='ローソク足';uw,lw=(h-np.maximum(o,c))/rg,(np.minimum(o,c)-l)/rg;big=rg>.8*at;lo5,hi5=l<=l.rolling(8).min(),h>=h.rolling(8).max()
    ev(K,'長いヒゲの反転(ピンバー)',big&(lw>.6)&lo5,big&(uw>.6)&hi5);ev(K,'長いヒゲの失敗(逆へ抜ける)',(uw.shift()>.6)&(c>hx)&big.shift(fill_value=False),(lw.shift()>.6)&(c<lx)&big.shift(fill_value=False));ev(K,'包み足',(c>o.shift())&(o<=c.shift())&(c.shift()<o.shift())&big,(c<o.shift())&(o>=c.shift())&(c.shift()>o.shift())&big);ev(K,'外側の足の引け方',(h>hx)&(l<lx)&(bd>.5),(h>hx)&(l<lx)&(bd<-.5));dj=bd.abs()<.1;ev(K,'十字線の後',dj.shift(fill_value=False)&(c>hx)&lo5.shift(fill_value=False),dj.shift(fill_value=False)&(c<lx)&hi5.shift(fill_value=False));ev(K,'三兵',on(((bd>.5)&(c>c.shift())).rolling(3).sum()==3),on(((bd<-.5)&(c<c.shift())).rolling(3).sum()==3));mid=(o.shift(2)+c.shift(2))/2;sm=(c.shift()-o.shift()).abs()<.3*at;ev(K,'明けの明星・宵の明星',(bd.shift(2)<-.5)&sm&(bd>.4)&(c>mid),(bd.shift(2)>.5)&sm&(bd<-.4)&(c<mid))
    ev(K,'はらみ足の抜け',(bd.shift(2)<-.5)&ins&(c>hx),(bd.shift(2)>.5)&ins&(c<lx));ev(K,'丸坊主',big&(bd>.9),big&(bd<-.9));ev(K,'キーリバーサル',(l<l.shift().rolling(10).min())&(c>c.shift())&(bd>.3),(h>h.shift().rolling(10).max())&(c<c.shift())&(bd<-.3));ev(K,'毛抜き',((l-lx).abs()<.05*at)&lo5&(c>o)&(c.shift()<o.shift()),((h-hx).abs()<.05*at)&hi5&(c<o)&(c.shift()>o.shift()));ev(K,'三法',(bd.shift(4)>.6)&(l.rolling(3).min().shift()>l.shift(4))&(c>h.shift(4))&(h.rolling(3).max().shift()<=h.shift(4)),(bd.shift(4)<-.6)&(h.rolling(3).max().shift()<h.shift(4))&(c<l.shift(4))&(l.rolling(3).min().shift()>=l.shift(4)))
    hc=(o+h+l+c)/4;ho=ema((hc.shift()+hc.shift(2))/2,2);flip('特殊な足','平均足の反転',hc-ho);flip('特殊な足','平均足スムーズドの反転',ema(ema(hc,10)-ema(ho,10),10));flip('特殊な足','練行足の反転',brick(c.values,at.values,1));flip('特殊な足','カギ足・P&Fの反転(3段)',brick(c.values,at.values/2,3));flip('特殊な足','新値三本足の反転',line3(c.values))
    # ---- 構造・波動・形
    M_='市場構造';F='チャートの形';W='波動';P,A,tp_,nf=swings(h.values,l.values,2);p=[S(P[:,i]) for i in range(8)];ag=[S(A[:,i]) for i in range(8)];ty=S(tp_);nf=S(nf);ix=S(np.arange(len(c)).astype(float));H0=p[0].where(ty>0,p[1]);L0=p[0].where(ty<0,p[1]);H1=p[2].where(ty>0,p[3]);L1=p[2].where(ty<0,p[3]);H2=p[4].where(ty>0,p[5]);L2=p[4].where(ty<0,p[5]);H3=p[6].where(ty>0,p[7]);L3=p[6].where(ty<0,p[7])
    aH,aL,bH,bL=ag[0].where(ty>0,ag[1]),ag[0].where(ty<0,ag[1]),ag[2].where(ty>0,ag[3]),ag[2].where(ty<0,ag[3]);ut,dt=(H0>H1)&(L0>L1),(H0<H1)&(L0<L1);uH,dL=on(c>H0),on(c<L0)
    ev(M_,'BOS(構造の継続)',uH&ut,dL&dt);ev(M_,'CHoCH(構造の転換)',uH&dt,dL&ut);ev(M_,'高値・安値の切り上げの完成',(nf<0)&(L0>L1)&(H0>H1),(nf>0)&(H0<H1)&(L0<L1));ev(M_,'更新の失敗',(nf<0)&dt.shift(fill_value=False)&(L0>L1),(nf>0)&ut.shift(fill_value=False)&(H0<H1))
    bk,_=zone(np.where(uH,1.,np.where(dL,-1.,0.)),np.where(uH,H0-.3*at,L0-.1*at),np.where(uH,H0+.1*at,L0+.3*at),h.values,l.values,c.values,30);ev(M_,'抜けた線への戻り(リテスト)',(bk>0)&(c>o).values,(bk<0)&(c<o).values);nx=.25*at
    ev(F,'ダブルボトム・トップ',on((c>H0)&((L0-L1).abs()<nx)&(H1>H0)),on((c<L0)&((H0-H1).abs()<nx)&(L1<L0)));ev(F,'トリプルボトム・トップ',on((c>np.maximum(H0,H1))&((L0-L1).abs()<2*nx)&((L1-L2).abs()<2*nx)),on((c<np.minimum(L0,L1))&((H0-H1).abs()<2*nx)&((H1-H2).abs()<2*nx)));ev(F,'逆三尊・三尊',on((c>np.maximum(H0,H1))&(L1<L0-nx)&(L1<L2-nx)&((L0-L2).abs()<at)),on((c<np.minimum(L0,L1))&(H1>H0+nx)&(H1>H2+nx)&((H0-H2).abs()<at)))
    tr_=(H0<H1)&(L0>L1);ev(F,'三角持ち合いの抜け',on((c>H0)&tr_),on((c<L0)&tr_));ev(F,'上昇三角・下降三角',on((c>H0)&((H0-H1).abs()<nx)&(L0>L1+nx)),on((c<L0)&((L0-L1).abs()<nx)&(H0<H1-nx)));a=(H0-H1)/(aH-bH);b=(L0-L1)/(aL-bL);ev(F,'ウェッジの抜け',on((c>H0)&(a<0)&(b<0)&(a<b)),on((c<L0)&(a>0)&(b>0)&(a<b)));br=(H0>H1)&(L0<L1);ev(F,'広がる形(メガホン)の失敗',on((c>L1)&br&(ty<0)),on((c<H1)&br&(ty>0)));ev(F,'箱の抜け(レクタングル)',on((c>H0)&((H0-H1).abs()<nx)&((L0-L1).abs()<nx)),on((c<L0)&((H0-H1).abs()<nx)&((L0-L1).abs()<nx)))
    pole=(c.shift(8)-c.shift(16))/at;ch=(h.shift().rolling(7).max()-l.shift().rolling(7).min())/at;ev(F,'旗・ペナントの抜け',on((pole>3)&(ch<2.5)&(c>h.shift().rolling(7).max())),on((pole<-3)&(ch<2.5)&(c<l.shift().rolling(7).min())));ev(F,'1-2-3の形',on((c>H0)&dt.shift(5,fill_value=False)&(L0>L1)),on((c<L0)&ut.shift(5,fill_value=False)&(H0<H1)));ev(F,'クアジモド',on((L0<L1)&(H0>H1)&(ty>0)&(l<=L1)&(c>L0)),on((H0>H1)&(L0<L1)&(ty<0)&(h>=H1)&(c<H0)));ev(F,'スリードライブ',(nf<0)&(L0<L1)&(L1<L2)&((L1-L0)<(L2-L1)),(nf>0)&(H0>H1)&(H1>H2)&((H0-H1)<(H1-H2)))
    c60,mn=c.shift(60),l.rolling(60).min();a=(l.shift(20).rolling(20).min()<=mn+at)&(h.shift(50).rolling(10).max()-mn>4*at);b=(h.shift(20).rolling(20).max()>=h.rolling(60).max()-at)&(h.rolling(60).max()-l.shift(50).rolling(10).min()>4*at);ev(F,'カップ(丸い底・天井)の縁の抜け',on(a&(c>h.shift(50).rolling(10).max())),on(b&(c<l.shift(50).rolling(10).min())));v1=(c-c.shift(4))/at;v2=(c.shift(4)-c.shift(8))/at;ev(F,'V字の反転',on((v2<-2)&(v1>2)),on((v2>2)&(v1<-2)))
    tH,tL=H0+a*0+(H0-H1)/(aH-bH)*(ix-aH),L0+(L0-L1)/(aL-bL)*(ix-aL);ev(F,'トレンドラインの抜け',on((c>tH)&(H0<H1)),on((c<tL)&(L0>L1)));ev(F,'トレンドラインでの反発',(l<=tL)&(c>tL)&(L0>L1)&(c>o),(h>=tH)&(c<tH)&(H0<H1)&(c<o));cw=(H0-(L0+(L0-L1)/(aL-bL)*(aH-aL)));ev(F,'チャネルの反対側に届く(逆へ)',on((l<=tH-cw)&(H0<H1)&(cw>0)),on((h>=tL+cw)&(L0>L1)&(cw>0)))
    g1=H1-L1;ev(W,'第3波の始まり',on((ty<0)&(c>H0)&(L0>L1)&((H0-L0)/(H0-L1)).between(.382,.786)&(L1<L2)),on((ty>0)&(c<L0)&(H0<H1)&((H0-L0)/(H1-L0)).between(.382,.786)&(H1>H2)));ev(W,'第5波の終わり',on((c>L1)&(L0<L1)&(L1<L2)&(H0<H1)&(H1<L3)),on((c<H1)&(H0>H1)&(H1>H2)&(L0>L1)&(L1>H3)));ev(W,'ABC修正の終わり',on((c>H0)&(L0<L1)&(H0<H1)&(H1>H2)&(L1>L2)),on((c<L0)&(H0>H1)&(L0>L1)&(L1<L2)&(H1<H2)))
    lg=(p[1]-p[0]);rt=lambda f_:p[0]+lg*f_
    for f_ in(.382,.5,.618,.786): ev('フィボナッチ',f'{f_:.1%}の戻りで反応',(ty>0)&(l<=rt(f_))&(c>rt(f_))&(c>o)&(lg.abs()>3*at),(ty<0)&(h>=rt(f_))&(c<rt(f_))&(c<o)&(lg.abs()>3*at))
    for f_ in(1.272,1.618): z_=p[2]+(p[1]-p[2])*f_;ev('フィボナッチ',f'{f_:.1%}の伸びに届く(逆へ)',on((ty>0)&(l<=z_)&((p[1]-p[2])<-2*at)),on((ty<0)&(h>=z_)&((p[1]-p[2])>2*at)))
    XA,AB,BC,CD=(p[4]-p[3]).abs(),(p[3]-p[2]).abs(),(p[2]-p[1]).abs(),(p[1]-p[0]).abs();AD=(p[3]-p[0]).abs();near=lambda a,b,t=.08:(a/b[0]-b[1]).abs()<t if isinstance(b,tuple) else (a-b).abs()<t
    for nm_,x1,x2 in(('ガートレー',(.55,.68),(.72,.85)),('バット',(.35,.53),(.84,.93)),('バタフライ',(.72,.85),(1.2,1.34)),('クラブ',(.35,.68),(1.52,1.7)),('シャーク・サイファー',(1.1,1.7),(.74,1.15))): a=(AB/XA).between(*x1)&(AD/XA).between(*x2)&(BC/AB).between(.35,.95 if 'シャ' not in nm_ else 2.3);ev('ハーモニック',nm_,a&(nf<0),a&(nf>0))
    a=(CD/AB).between(.9,1.1)&(BC/AB).between(.5,.8);ev('ハーモニック','AB=CD',a&(nf<0),a&(nf>0))
    # ---- ICT・需給
    I='ICT・需給';fu,fd=(l>h.shift(2))&(bd.shift()>.5),(h<l.shift(2))&(bd.shift()<-.5);mk=np.where(fu,1.,np.where(fd,-1.,0.));ev(I,'FVGができた向きへ',fu&(rg.shift()>1.5*at),fd&(rg.shift()>1.5*at));y,z_=zone(mk,np.where(fu,h.shift(2),h),np.where(fu,l,l.shift(2)),h.values,l.values,c.values,60);ev(I,'FVGへの戻り',y>0,y<0);ev(I,'FVGの反転(IFVG)',z_>0,z_<0)
    ds=(rg>1.5*at.shift())&(bd.abs()>.6);a,b=ds&(c>H0)&(c.shift()<=H0),ds&(c<L0)&(c.shift()>=L0);ob=np.where(a,1.,np.where(b,-1.,0.));y,z_=zone(ob,l.rolling(3).min().values,np.where(a,np.maximum(o,c).rolling(3).min(),h.rolling(3).max()),h.values,l.values,c.values,80);ev(I,'変位(ディスプレイスメント)',a,b);ev(I,'オーダーブロックへの戻り',y>0,y<0);ev(I,'ブレーカーブロック',z_>0,z_<0)
    eL,eH=((L0-L1).abs()<.15*at),((H0-H1).abs()<.15*at);ev(I,'そろった安値・高値の掃き',eL&(l<np.minimum(L0,L1))&(c>np.minimum(L0,L1)),eH&(h>np.maximum(H0,H1))&(c<np.maximum(H0,H1)));ev(I,'直近の安値・高値の掃き',(l<L0)&(c>L0)&(c>o),(h>H0)&(c<H0)&(c<o));a=((l<L0)&(c>L0)).rolling(10).max()>0;b=((h>H0)&(c<H0)).rolling(10).max()>0;ev(I,'掃きの後の構造転換(MSS)',on(a&(c>H0)),on(b&(c<L0)));ev(I,'掃きの後のFVG',a&fu,b&fd);hl=h.shift().rolling(40).max();lo_=l.shift().rolling(40).min();eq=(hl+lo_)/2;ot=(c-lo_)/(hl-lo_);ev(I,'OTE(62〜79%)で反応',ut&(l<=H0-.705*(H0-L0))&(c>o)&(c>H0-.79*(H0-L0)),dt&(h>=L0+.705*(H0-L0))&(c<o)&(c<L0+.79*(H0-L0)));ev(I,'CISD(始値の連なりの割り返し)',on((c>o.shift().rolling(3).max())&((c.shift()<o.shift()).rolling(3).sum()==3)),on((c<o.shift().rolling(3).min())&((c.shift()>o.shift()).rolling(3).sum()==3)))
    q=at.shift()/at.shift(20)<.8;ev(I,'蓄積・操作・分配(AMD)',q&(l<lo_)&(c>lo_),q&(h>hl)&(c<hl));ev('ワイコフ','スプリング・アップスラスト',((hl-lo_)<6*at)&(l<lo_)&(c>lo_+.2*at),((hl-lo_)<6*at)&(h>hl)&(c<hl-.2*at))
    # ---- 速度・統計
    Y='速度・時間';ve=(c-c.shift(5))/at;ac=ve-ve.shift(5);ev(Y,'速さが2値幅を越える',up(ve,2.5),dn(ve,-2.5));ev(Y,'加速の向きが変わる',up(ac,2.),dn(ac,-2.));ev(Y,'減速(逆へ)',(ve.shift(5)<-2.5)&up(ve,-.5),(ve.shift(5)>2.5)&dn(ve,.5));nh=(h>h.shift().rolling(20).max()).rolling(10).sum();nl=(l<l.shift().rolling(20).min()).rolling(10).sum();ev(Y,'高値更新の頻度',up(nh,4.),up(nl,4.));tt=ix-ix.where(h>=h.rolling(50).max()).ffill();tu=ix-ix.where(l<=l.rolling(50).min()).ffill();ev(Y,'更新が止まって長い(逆へ)',tu==20,tt==20)
    X_='統計';z=(c-m50)/c.rolling(50).std();ev(X_,'Zスコア2から戻る',up(z,-2.),dn(z,2.));ev(X_,'Zスコア2を越える',up(z,2.),dn(z,-2.));cs=S(cusum(r.values,r.rolling(100).std().shift().values,5.));ev(X_,'変化点(CUSUM)',cs>0,cs<0);rn=r/r.rolling(50).std();ev(X_,'3σの動きに続く',rn>3,rn<-3);ev(X_,'3σの動きの後の戻り',(rn.shift()<-3)&(r>0),(rn.shift()>3)&(r<0));skw=r.rolling(50).skew();ev(X_,'歪みの符号の変化',up(skw,.5),dn(skw,-.5));a1=r.rolling(50).corr(r.shift());ev(X_,'自己相関と直近の向き',on(a1>.15)&(r>0)|on(a1<-.15)&(r<0),on(a1>.15)&(r<0)|on(a1<-.15)&(r>0));qh,ql=r.shift().rolling(100).quantile(.97),r.shift().rolling(100).quantile(.03);ev(X_,'分位点を越える動き',r>qh,r<ql)
    f1=np.exp(-2j*np.pi*np.arange(40)/40);co=S(np.r_[np.full(39,np.nan),np.convolve((c-c.ewm(span=80).mean()).values,f1,'valid').real]);ev(X_,'40本の周期の谷・山',up(co,co.shift())&(co<0),dn(co,co.shift())&(co>0))
    # ======== 状態(場面)
    for n_,a,b in(('平均200の上',c>m200,c<m200),('平均20>50>200の並び',(m20>m50)&(m50>m200),(m20<m50)&(m50<m200)),('一目の雲の上',c>ct,c<cb),('スーパートレンド',su>0,su<0),('構造が切り上げ',ut,dt),('MACDの符号',mc>0,mc<0),('DMIの優勢',dp>dq,dp<dq),('RSIが50の上',rsi>50,rsi<50),('回帰の傾き',sl>0,sl<0),('平均足の色',hc>ho,hc<ho),('直近の足3本の向き',c>c.shift(3),c<c.shift(3))): st('流れの状態',n_+'↑',a);st('流れの状態',n_+'↓',b)
    for n_,a in(('ADX25超',ad>25),('ADX20未満',ad<20),('ADXが上昇中',ad>ad.shift(3)),('回帰のR2が高い',r2>.6),('回帰のR2が低い',r2<.2),('効率比が高い',er>.5),('効率比が低い',er<.2)): st('流れの強さ',n_,a)
    for n_,a in(('RSI 60〜80',rsi.between(60,80)),('RSI 20〜40',rsi.between(20,40)),('RSI 中立',rsi.between(45,55)),('ストキャス80超',s3>80),('ストキャス20未満',s3<20),('CCI 100超',cci>100),('CCI -100未満',cci<-100),('買われすぎが続く',(rsi>65).rolling(5).sum()==5),('売られすぎが続く',(rsi<35).rolling(5).sum()==5)): st('勢いの状態',n_,a)
    q=bw.rolling(250,min_periods=120).rank(pct=True);ap=(at/c).rolling(250,min_periods=120).rank(pct=True);yz=np.log(h/l)**2;pk_=np.sqrt(yz.rolling(20).mean()/(4*np.log(2)));cv=np.log(c).diff().rolling(20).std()
    for n_,a in(('バンド幅が下位2割',q<.2),('バンド幅が上位2割',q>.8),('ATRが下位2割',ap<.2),('ATRが上位2割',ap>.8),('ATRが拡大中',at>at.shift(10)*1.15),('ATRが縮小中',at<at.shift(10)*.87),('往復の多い値動き(パーキンソン比)',pk_>1.1*cv),('一方向の値動き(パーキンソン比)',pk_<.85*cv),('尖りが大きい',r.rolling(50).kurt()>4)): st('値幅の状態',n_,a)
    for n_,a in(('割高の側(プレミアム)',ot>.5),('割安の側(ディスカウント)',ot<.5),('範囲の上2割',ot>.8),('範囲の下2割',ot<.2),('平均から2ATR上',c>m50+2*at),('平均から2ATR下',c<m50-2*at)): st('位置の状態',n_,a)
    en=S(entropy(c.values,50));eq_=en.rolling(250,min_periods=120).rank(pct=True);v16=np.log(c).diff(16).rolling(200).std()**2/(16*np.log(c).diff().rolling(200).std()**2)
    for n_,a in(('分散比が高い(続きやすい)',v16>1.15),('分散比が低い(戻りやすい)',v16<.85),('エントロピーが低い',eq_<.2),('エントロピーが高い',eq_>.8),('自己相関がプラス',a1>.1),('自己相関がマイナス',a1<-.1),('歪みがプラス',skw>.5),('歪みがマイナス',skw<-.5)): st('統計の状態',n_,a)
    for n_,a in(('直前が大陽線',bd>.7),('直前が大陰線',bd<-.7),('直前が小さい足',rg<.6*at),('上ヒゲが長い',uw>.5),('下ヒゲが長い',lw>.5),('実体が拡大中',(c-o).abs()>(c-o).abs().shift()*1.5)): st('足の状態',n_,a)
    # ======== 終わり方(買いを閉じる, 売りを閉じる)
    for n_ in('平均20を値段が越える','スーパートレンドの反転','パラボリックSARの反転','DMIの交差','MACDヒストの折り返し','平均足の反転','包み足','CHoCH(構造の転換)','RSI 30・70から戻る','長いヒゲの反転(ピンバー)','ドンチャン20の中央','回帰直線の傾き','一目 転換線と基準線の交差','MACDの乖離','減速(逆へ)'): _,a,b=E[n_];ex(n_+'(反対)',b,a)
    ex('2σの帯に届く',h>=bu,l<=bl_);ex('平均20に届く',h>=m20,l<=m20);ex('RSIが70・30に届く',rsi>70,rsi<30);ex('直近の高値・安値に届く',h>=H0,l<=L0);ex('ATRの急増',at>1.3*at.shift(14),at>1.3*at.shift(14));ex('帯が縮む',on(q<.2),on(q<.2));ex('ADXの低下',(ad<ad.shift())&(ad.shift()<ad.shift(2)),(ad<ad.shift())&(ad.shift()<ad.shift(2)))
    return E,Z,Q
