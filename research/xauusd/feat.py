"""T010 15分足の状態量。すべて、その足の確定時点で分かる値だけ。上位足は確定した足のみ。"""
from eng import *
from events import events,blocked
TF=int(__import__('os').environ.get('XAU_TF','15'))   # 判断に使う足(分)。既定は15
def P(x,n=1):
    r=np.full(len(x),np.nan);r[n:]=np.asarray(x,float)[:-n];return r
def ema(x,n): return pd.Series(x).ewm(span=n,adjust=False,min_periods=n).mean().values
def rm(x,n,f='mean',mp=None): return getattr(pd.Series(x).rolling(n,min_periods=mp or n),f)().values
def up(x,y): return (x>y)&(P(x)<=(P(y) if np.ndim(y) else y))
def dn(x,y): return (x<y)&(P(x)>=(P(y) if np.ndim(y) else y))
def recent(b,n): return rm(np.asarray(b,float),n,'max',1)>0
def swings(h,l,k):
    """左右k本の山と谷。確定(k本後)してから直近2つを返す。"""
    n=len(h);H=pd.Series(h);L=pd.Series(l);a=(H==H.rolling(2*k+1,center=True).max()).values;b=(L==L.rolling(2*k+1,center=True).min()).values;o=[]
    for f,x in((a,h),(b,l)):
        r1=np.full(n,np.nan);r2=r1.copy();p=q=np.nan
        for i in range(n):
            if i>=k and f[i-k] and x[i-k]!=p: q=p;p=x[i-k]
            r1[i]=p;r2[i]=q
        o+=[r1,r2]
    return o
def feats(A):
    d=A.d.assign(i=np.arange(len(A.d)));g=d.groupby(d.srv.dt.floor(f'{TF}min')).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'),v=('v','sum'),utc=('utc','last'),i0=('i','first'),i1=('i','last'))
    t=g.index;F={};F['o'],F['h'],F['l'],F['c'],F['v']=[g[k].values.astype(float) for k in 'ohlcv'];o,h,l,c,v=[F[k] for k in 'ohlcv'];n=len(c)
    tr=np.maximum(h,P(c))-np.minimum(l,P(c));F['a']=(60/TF)**.5*rm(tr,840//TF);a=F['a'];F['tr']=tr
    F['rng']=np.maximum(h-l,.01);F['body']=c-o;F['clv']=(c-l)/F['rng'];F['uw']=(h-np.maximum(o,c))/F['rng'];F['lw']=(np.minimum(o,c)-l)/F['rng']
    for k in(20,50,200): F[f'e{k}']=ema(c,k)
    day=t.normalize();F['day']=day.values;gd=pd.Series(day);k0=lambda x:pd.Series(x).groupby(day.values)
    F['m']=(t.hour*60+t.minute).values;F['nb']=k0(c).cumcount().values
    pv=k0((h+l+c)/3*v).cumsum().values;V=k0(v).cumsum().values;F['vw']=pv/V;F['vs']=np.sqrt(np.maximum(k0(((h+l+c)/3)**2*v).cumsum().values/V-F['vw']**2,1e-9))
    F['do']=k0(o).transform('first').values;F['dh']=k0(h).cummax().groupby(day.values).shift().values;F['dl']=k0(l).cummin().groupby(day.values).shift().values   # 今の足を除く当日高安
    D=A.D;al=lambda x:np.asarray(pd.Series(x).reindex(day).values,float)
    F['ph'],F['pl'],F['pc'],F['po'],F['da']=al(D.h.shift()),al(D.l.shift()),al(D.c.shift()),al(D.o.shift()),al(D.atr)
    F['pph'],F['ppl'],F['ppc']=al(D.h.shift(2)),al(D.l.shift(2)),al(D.c.shift(2));F['d20']=al(D.c.rolling(20).mean().shift());F['d20p']=al(D.c.rolling(20).mean().shift(4));F['dsd']=al(D.c.rolling(20).std().shift());F['dh20']=al(D.h.rolling(20).max().shift());F['dl20']=al(D.l.rolling(20).min().shift());F['dh60']=al(D.h.rolling(60).max().shift())
    F['d10e']=al(((D.c-D.c.shift(10)).abs()/D.c.diff().abs().rolling(10).sum()).shift());F['datr5']=al(((D.h-D.l).rolling(5).mean()/D.atr).shift())
    wk=(day-pd.to_timedelta(day.dayofweek,unit='D'));W=A.d.groupby((A.d.srv.dt.normalize()-pd.to_timedelta(A.d.srv.dt.dayofweek,unit='D'))).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'));aw=lambda x:x.reindex(wk).values.astype(float)
    F['wo'],F['pwh'],F['pwl'],F['pwc'],F['dow']=aw(W.o),aw(W.h.shift()),aw(W.l.shift()),aw(W.c.shift()),day.dayofweek.values
    def win(a_,b_):
        k=(F['m']>=a_)&(F['m']<b_);x=pd.Series(np.where(k,h,np.nan)).groupby(day.values).transform('max').values;y=pd.Series(np.where(k,l,np.nan)).groupby(day.values).transform('min').values;z=F['m']>=b_-TF   # 区間の最後の足が確定した後だけ
        return np.where(z,x,np.nan),np.where(z,y,np.nan)
    F['ah'],F['al']=win(180,540);F['lh'],F['ll']=win(600,900);F['nh'],F['nl']=win(930,1020)
    F['s1h'],F['s2h'],F['s1l'],F['s2l']=swings(h,l,3)
    for q,z in(('H','1h'),('Q','4h')):
        b=A.d.groupby(A.d.srv.dt.floor(z)).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'));bi=b.index;ed=bi+pd.Timedelta(z);pos=np.searchsorted(ed.values,(t+pd.Timedelta(f'{TF}min')).values,side='right')-1   # 確定済みの最後の足
        ok=pos>=0;pp=np.maximum(pos,0);f=lambda x:np.where(ok,np.asarray(x,float)[pp],np.nan)
        F[q+'o'],F[q+'h'],F[q+'l'],F[q+'c']=[f(b[k]) for k in 'ohlc'];F[q+'h1'],F[q+'l1'],F[q+'c1'],F[q+'o1']=f(b.h.shift()),f(b.l.shift()),f(b.c.shift()),f(b.o.shift());F[q+'e20'],F[q+'e50']=f(ema(b.c.values,20)),f(ema(b.c.values,50));F[q+'e20p']=f(P(ema(b.c.values,20),3))
        w=swings(b.h.values,b.l.values,2)
        for nme,x in zip(('sh1','sh2','sl1','sl2'),w): F[q+nme]=f(x)
        m=pd.Series(b.c.values);sd=m.rolling(20).std();bw=(sd/m.rolling(20).mean());F[q+'bw']=f(bw.rolling(100,min_periods=50).rank(pct=True).values)
        x=np.sign(b.c-b.o).values;s=np.zeros(len(x))
        for i in range(1,len(x)): s[i]=s[i-1]+x[i] if s[i-1]*x[i]>0 else x[i]
        F[q+'run']=f(s)
    dl=pd.Series(c).diff();r=lambda k:100-100/(1+dl.clip(lower=0).ewm(alpha=1/k,adjust=False).mean()/(-dl.clip(upper=0)).ewm(alpha=1/k,adjust=False).mean().replace(0,np.nan));F['rsi']=r(14).values
    mc=ema(c,12)-ema(c,26);F['mac']=mc-pd.Series(mc).ewm(span=9,adjust=False).mean().values
    F['er']=np.abs(c-P(c,24))/rm(np.abs(np.r_[np.nan,np.diff(c)]),24,'sum');F['vr']=rm(tr,8)/rm(tr,96);F['bbm']=rm(c,20);F['bbs']=rm(c,20,'std');F['bwr']=pd.Series(F['bbs']/c).rolling(480,min_periods=200).rank(pct=True).values
    slot=pd.Series(v).groupby(F['m']);F['rv']=v/slot.transform(lambda x:x.shift().rolling(20,min_periods=10).mean()).values
    for k in(1,2,4,8,16,48): F[f'r{k}']=(c-P(c,k))/a
    for k in(4,8,16,48,96): F[f'hh{k}']=P(rm(h,k,'max'));F[f'll{k}']=P(rm(l,k,'min'))
    F['cc']=np.zeros(n);x=np.sign(c-o)
    for i in range(1,n): F['cc'][i]=F['cc'][i-1]+x[i] if F['cc'][i-1]*x[i]>0 else x[i]
    ob=np.where(c>P(c),v,np.where(c<P(c),-v,0.));F['obv']=rm(ob,16,'sum')/rm(v,16,'sum');F['ac']=pd.Series(np.r_[np.nan,np.diff(c)]).rolling(48).corr(pd.Series(P(np.r_[np.nan,np.diff(c)]))).values
    F['r50']=np.round(c/50)*50;F['r10']=np.round(c/10)*10;pv_=(F['ph']+F['pl']+F['pc'])/3;F['pv']=pv_;F['pr1']=2*pv_-F['pl'];F['ps1']=2*pv_-F['ph']
    for s,z in(('ag','XAGUSD'),('jp','USDJPY')):
        u=pd.read_parquet(S+z+'_u.pq').set_index('srv').c;u=u[u.index<=A.d.srv.iloc[-1]];x=u.reindex(t+pd.Timedelta(f'{TF-1}min'),method='ffill',tolerance=pd.Timedelta('20min')).values.astype(float);F[s]=x
        q=np.r_[np.nan,np.diff(np.log(x))];sd=rm(q,96,'std',60)
        for k in(4,16): F[f'{s}{k}']=(np.log(x)-P(np.log(x),k))/(sd*k**.5)
    q=np.r_[np.nan,np.diff(np.log(c))];sd=rm(q,96,'std',60)
    for k in(4,16): F[f'g{k}']=(np.log(c)-P(np.log(c),k))/(sd*k**.5)
    F['agh'],F['agl']=P(rm(F['ag'],48,'max',40)),P(rm(F['ag'],48,'min',40));gs=np.log(c/F['ag']);F['gsz']=(gs-rm(gs,480,'mean',300))/rm(gs,480,'std',300);F['cj']=pd.Series(q).rolling(96,min_periods=60).corr(pd.Series(np.r_[np.nan,np.diff(np.log(F['jp']))])).values
    u=g.utc.dt.floor(f'{TF}min')+pd.Timedelta(f'{TF}min')   # 足の終わりの時刻(=次に入れる時刻)
    for k,z in(('ln','Europe/London'),('ny','America/New_York'),('cn','Asia/Shanghai'),('jt','Asia/Tokyo')):
        w=u.dt.tz_localize('UTC').dt.tz_convert(z);F[k]=(w.dt.hour*60+w.dt.minute).values
    F['um']=(u.dt.hour*60+u.dt.minute).values
    from fund import dirs
    H=dirs(D,A);fd=lambda k:np.nan_to_num(np.sign(al(H[1,k])));F['fL'],F['fM'],F['fS']=fd('長'),fd('中'),fd('短')
    E=events();ev=E.t.values.astype('datetime64[ns]');j=np.searchsorted(ev,(t+pd.Timedelta(f'{TF}min')).values.astype('datetime64[ns]'),side='right')-1;F['evh']=np.where(j>=0,((t+pd.Timedelta(f'{TF}min')).values.astype('datetime64[ns]')-ev[np.maximum(j,0)])/np.timedelta64(1,'h'),np.nan)
    F['blk']=blocked((t+pd.Timedelta(f'{TF}min')).values,E)
    # 基準の建玉: 買い=H1の山を上抜けて保有し谷を割るまで / 売り=H1の谷を1ATR以上の勢いで割って保有しH1の20本平均を戻すまで
    def hold(en,ex,s):
        e=np.full(n,np.nan);pk=e.copy();ag=e.copy();on=False
        for i in range(n):
            if on and (ex[i] or day[i]!=day[i-1]): on=False
            if not on and en[i]: on=True;p=c[i];m=0.;k=0
            if on: x=s*(c[i]-p);m=max(m,x);e[i]=x/a[i];pk[i]=m/a[i];ag[i]=k;k+=1
        return e,pk,ag
    F['Lp'],F['Lk'],F['Lg']=hold(up(c,F['Hsh1']),c<F['Hsl1'],1);F['Sp'],F['Sk'],F['Sg']=hold(dn(c,F['Hsl1'])&(F['r4']<=-1),c>F['He20'],-1)
    F['bar']=np.repeat(np.arange(n),(g.i1-g.i0+1).values);F['i0'],F['i1']=g.i0.values,g.i1.values;F['t']=t;return F
if __name__=='__main__':
    import time;s=time.time();A=Data('2025-12-31 23:59');F=feats(A);print(len(F['c']),time.time()-s)
    for k,x in F.items():
        if k not in('t','day') and np.asarray(x).dtype!=bool:
            q=np.isnan(np.asarray(x,float));print(k,f'欠{q.mean()*100:.1f}%',end=' ')
    print('\n基準の買い保有',np.mean(~np.isnan(F['Lp'])),'売り保有',np.mean(~np.isnan(F['Sp'])))
