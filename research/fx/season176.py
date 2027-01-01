"""176巡目: 売買せざるを得ない注文を、季節・期日・休場・決まりの軸で測る。決めごとは ../xauusd/TICK_RESULTS.md。使い方: season176.py"""
import sys,os,math,numpy as np,pandas as pd,ephem,fx
from datetime import datetime,timedelta
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../xauusd/loop');import engine
D=pd.Timestamp;CUR=fx.CUR;E0=pd.Timestamp(1970,1,1)
def el(t): s,m=ephem.Sun(t),ephem.Moon(t);return math.degrees(float(ephem.Ecliptic(m).lon-ephem.Ecliptic(s).lon))%360
DIW=[next(D(d) for d in (datetime(y,10,17)+timedelta(k) for k in range(30)) if 348<=el(d+timedelta(hours=12.3))<360) for y in range(2005,2025)]
CNY=[D((ephem.next_new_moon(datetime(y,1,20,16)).datetime()+timedelta(hours=8)).date()) for y in range(2005,2026)]
def nth(y,m,wd,n):
    d=D(y,m,1);d+=pd.Timedelta(days=(wd-d.dayofweek)%7+7*(n-1));return d
def last(y,m,wd): d=D(y,m,1)+pd.offsets.MonthEnd(0);return d-pd.Timedelta(days=(d.dayofweek-wd)%7)
def easter(y):
    a=y%19;b,c=divmod(y,100);d,e=divmod(b,4);g=(8*b+13)//25;h=(19*a+b-d-g+15)%30;i,k=divmod(c,4);l=(32+2*e+2*i-h-k)%7;m=(a+11*h+19*l)//433;n=(h+l-7*m+90)//25;return D(y,n,(h+l-7*m+33*n+19)%32)
def obs(d): return d+pd.Timedelta(days={5:-1,6:1}.get(d.dayofweek,0))
HOL=sorted({x for y in range(2005,2026) for x in [nth(y,1,0,3),nth(y,2,0,3),last(y,5,0),nth(y,9,0,1),easter(y)-pd.Timedelta(days=2)]+[obs(D(y,7,4)),obs(D(y,12,25)),obs(D(y,1,1))] if x.dayofweek in(0,4)})
class Side:
    def __init__(s,S,B):
        g=s.g=engine.Side(engine.W+S+'.npz');s.T=[]
        s.T.append(s.mk(g.ms,g.b,np.log(g.O.astype(float)),np.where(g.N>0,g.N/g.O,np.nan),.0086*np.nan_to_num(g.N/g.O),g.live,np.nan_to_num(g.fin/g.O),0*g.O))
        for j in range(7): s.T.append(s.mk(B.ms,B.b,B.O[:,j],B.vol[:,j],B.cost[:,j],B.live[:,j]&~B.st,np.minimum(B.fin[:,j],0),np.maximum(B.fin[:,j],0),True))
        s.ud=pd.DatetimeIndex(E0+pd.to_timedelta(np.unique(g.day),unit='D'));s.h=[s.ud<D(2015,1,1)]
    def mk(s,ms,b,x,u,c,ok,fl,fs,fxx=False):
        b=np.r_[0,np.cumsum(np.diff(ms)>8*86400000)];m=type('M',(),{})();m.__dict__.update(ms=ms,b=b,x=x,u=u,c=c,ok=ok,fl=fl if fxx else -fl,fs=-fs);L=pd.to_datetime(ms,unit='ms',utc=True);lo=L.tz_convert('Europe/London');h=lo.hour*60+lo.minute;q=lo.tz_localize(None).normalize();i=np.flatnonzero((h==720)&(lo.dayofweek<5)&np.isfinite(x));m.d=q[i];m.i=i;m.cl=pd.Series(x[i],index=m.d);m.v=m.cl.diff().rolling(60,min_periods=40).std()
        n=L.tz_convert('America/New_York');hn=n.hour*60+n.minute;k=np.flatnonzero(hn==960);m.ny=pd.Series(k,index=n.tz_localize(None).normalize()[k]);m.day=L.tz_localize(None).normalize();return m
def z(m,k,n):
    """k番目の営業日までの n 営業日の変化。その日のロンドン12:00までに分かる値"""
    if k-n<0 or not m.v.iloc[k]>0: return 0.
    return float(np.clip((m.cl.iloc[k]-m.cl.iloc[k-n])/(m.v.iloc[k]*n**.5),-1,1))
def pay(m,a,e,s):
    """節目 a から e まで持つ。戻り: 日ごとの損益(揺れの単位)"""
    while a<e and not m.ok[a]: a+=1
    if a>=e or m.b[a]!=m.b[e] or not m.u[a]>0 or not s: return None
    r=s*np.diff(m.x[a:e+1])+(s*m.fl[a:e] if s>0 else -s*m.fs[a:e]);r=r/m.u[a];r[0]-=abs(s)*m.c[a]/m.u[a];r[-1]-=abs(s)*m.c[e]/m.u[a];return pd.Series(r,index=m.day[a:e])
def legs(nm,sh,m):
    """(建てる日, 閉じる日, 向き)。sh: 営業日のずらし。日は営業日の番号"""
    d=m.d;n=len(d);gap=np.r_[True,np.diff(d.values).astype('timedelta64[D]').astype(int)<8]   # データの範囲外と、切れ目の中の日は使わない
    at=lambda t,side='left':int(d.searchsorted(t,side)) if d[0]<=t<=d[-1]+pd.Timedelta(days=1) and gap[min(d.searchsorted(t),n-1)] else -10**6;o=[];add=lambda a,e,f:(0<=a+sh<e+sh<n) and o.append((a+sh,e+sh,f(a+sh)));L=lambda s:(lambda k:s);ys=range(2005,2025)
    if nm=='季節 ディワリ': [add(at(x)-20,at(x-pd.Timedelta(days=2)),L(1)) for x in DIW]
    if nm=='季節 旧正月': [add(at(x)-20,at(x)-1,L(1)) for x in CNY]
    ye=[at(D(y,12,31),'right')-1 for y in ys]
    if nm=='季節 年末の税':
        for a in ye: add(a-10,a,lambda k:z(m,k,240));add(a,a+10,lambda k:-z(m,k,250))
    if nm=='季節 日本の決算': [add(e-10,e,L(1)) for y in ys for mo in(3,9) for e in[at(D(y,mo,1)+pd.offsets.MonthEnd(0),'right')-1]]
    q=[at(D(y,mo,1)+pd.offsets.MonthEnd(0),'right')-1 for y in ys for mo in(3,6,9,12)]
    if nm=='期日 四半期末の配分':
        for e in q: add(e-3,e,lambda k:-z(m,k,60));add(e,e+3,lambda k:z(m,k,63))
    if nm=='期日 商品指数': [add(at(D(y,1,2))+4,at(D(y,1,2))+9,lambda k:-z(m,k,250)) for y in ys]
    if nm=='期日 四半期末のドル':
        for e in q: add(e-3,e,L(-1));add(e,e+3,L(1))
    if nm=='休場 中国': [add(at(x)-1,at(x+pd.Timedelta(days=6)),L(-1)) for x in CNY+[D(y,10,1) for y in ys]]
    if nm=='決まり 揺れ':
        v=m.cl.diff();r=(v.rolling(5).std()/v.rolling(60,min_periods=40).std()).values;k=np.flatnonzero((r[1:]>1.5)&~(r[:-1]>1.5))+1;[add(int(a),int(a)+3,lambda k:-z(m,k,60)) for a in k]
    return o
def days(nm,sh,m):
    """手じまいの形: ロンドン12:00から同じ日のニューヨーク16:00まで"""
    if nm=='休場 連休': k=[int(m.d.searchsorted(h))-1 for h in HOL if m.d[0]<h<=m.d[-1]];k=[x+sh for x in k]
    else:
        hs=pd.DatetimeIndex(HOL);near={m.d[int(m.d.searchsorted(h))-1] for h in HOL if 0<m.d.searchsorted(h)<=len(m.d)};k=[i for i,x in enumerate(m.d) if x.dayofweek==(4+sh)%5 and x not in near]
    return [(m.i[i],int(m.ny[m.d[i]]),-z(m,i,20)) for i in k if 0<=i<len(m.d) and m.d[i] in m.ny.index]
WHO={'季節 日本の決算':[2],'期日 四半期末のドル':range(1,8)}
NAMES=['季節 ディワリ','季節 旧正月','季節 年末の税','季節 日本の決算','期日 四半期末の配分','期日 商品指数','期日 四半期末のドル','休場 中国','休場 連休','休場 週末','決まり 揺れ']
def test(Ss,nm,sh):
    """戻り: 1回ごとの損益(期間ごと)、日ごとの損益"""
    ev,dy=[],[]
    for S in Ss:
        R={};Y=[]
        for j in WHO.get(nm,[0]):
            m=S.T[j];L=days(nm,sh,m) if nm in('休場 連休','休場 週末') else [(m.i[a],m.i[e],s) for a,e,s in legs(nm,sh,m)]
            for n,(a,e,s) in enumerate(L):
                if m.b[a]!=m.b[min(e,len(m.b)-1)]: continue
                y=pay(m,a,e,s)
                if y is not None: R.setdefault(pd.Timestamp(m.ms[a],unit='ms').normalize(),[]).append(y.sum());Y.append(y/len(WHO.get(nm,[0])))
        ev.append(np.array([np.mean(v) for v in R.values()]));dy.append((pd.concat(Y).groupby(level=0).sum() if Y else pd.Series(dtype=float)).reindex(S.ud).fillna(0.))
    return ev,dy
if __name__=='__main__':
    Ss=[Side(s,fx.Box(s)) for s in 'AB'];print('ディワリ',[str(x)[:10] for x in DIW]);ok=[];DY={}
    def gain(dy):
        o=[]
        for k in(0,1):
            z_=Ss[1-k];sd=(z_.g.c[z_.g.wk].std(),dy[1-k].values[z_.g.wk].std());o.append(round(Ss[k].g.gain(dy[k].values,sd),3))
        return o
    for nm in NAMES:
        ev,dy=test(Ss,nm,0);DY[nm]=dy;a=np.concatenate(ev);v=[x.mean() for x in ev];t=a.mean()/(a.std(ddof=1)/len(a)**.5);W=[]
        for sh in(range(1,5) if nm=='休場 週末' else [k for k in range(-60,61,5) if k]): W.append(min(x.mean() for x in test(Ss,nm,sh)[0]))
        pos=np.mean(np.array(W)<min(v))*100;g=min(v)>0 and t>=2 and pos>90;ok+=[nm]*int(g)
        print(nm,'回数',[len(x) for x in ev],'1回の費用後(1日の揺れの倍数)',np.round(v,3),'平均÷誤差',round(t,2),'ずらした相手での位置',round(pos),'候補2への差',gain(dy),'★' if g else '',flush=True)
    for ax in('季節','期日','休場','決まり',''):
        L=[n for n in NAMES if n.startswith(ax)];dy=[sum(DY[n][k]/DY[n][1-k].std() for n in L) for k in(0,1)];print('軸まとめ',ax or '全部',len(L),'年率',[round(S.g.whole(y.values),2) for S,y in zip(Ss,dy)],'差',gain(dy))
    print('進んだ形',ok)
