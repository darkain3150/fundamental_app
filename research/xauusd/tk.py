"""ティックの約定計算。価格は0.001$の整数、時刻はUTCミリ秒。
費用: 口座の指定(スプレッド3pips、滑り片道0.5pips)を、気配の中値の両側に置く。real=True なら実際の気配のAsk/Bidを使う(滑りは同じ)。
決済: 入ってから HOLD ミリ秒たつまで何も判定しない(R40)。その後の最初の気配から、損切り→利確→時間の順に、そのティックの値で決済する。損切りは飛んだ値のまま受ける。"""
import os,glob,numpy as np,pandas as pd
from numba import njit
W=os.environ['XAU_WORK']+'/duka/npz/';HOLD=6000;SP=300;SL=50
def weeks(a='2026-01-01',b='2027-01-01'): return [f for f in sorted(glob.glob(W+'2*.npz')) if '.tmp' not in f and a<=os.path.basename(f)[:10]<b]
def load(f):
    z=np.load(f);return z['t'].astype(np.int64),z['a'].astype(np.int64),z['b'].astype(np.int64),z['av'],z['bv']
def secs(t,a,b,av,bv):
    """1秒ごとの表。行は sec 秒までに届いた気配だけで作る。値のない秒は、直前の気配を持ち越し、更新数0とする。"""
    t0=t[0]//1000+1;k=((t+999)//1000-t0).astype(np.int64);k[k<0]=0;n=int(k[-1])+1
    last=np.searchsorted(k,np.arange(n),side='right')-1
    d=np.diff(a,prepend=a[0]);e=np.diff(b,prepend=b[0]);bc=lambda w:np.bincount(k,weights=w,minlength=n)
    s=np.full(n,0);np.maximum.at(s,k,a-b);m=a+b
    hi=np.full(n,-1);np.maximum.at(hi,k,m);lo=np.full(n,1<<60);np.minimum.at(lo,k,m)
    hi=np.where(hi<0,m[last],hi)/2;lo=np.where(lo==1<<60,m[last],lo)/2
    r=dict(last=last,m=m[last]/2,hi=hi,lo=lo,sp=(a-b)[last],spx=np.maximum(s,(a-b)[last]),cnt=bc(np.ones(len(t))),au=bc(d>0),ad=bc(d<0),bu=bc(e>0),bd=bc(e<0),av=bc(av),bv=bc(bv),age=(t0+np.arange(n))*1000-t[last],sec=t0+np.arange(n))
    g=r['age']<=60000;r={k:v[g] for k,v in r.items()}   # 休場(60秒を超えて気配がない間)の行は作らない。残すと値幅の物差しが0に近づく(W085)
    q=np.arange(g.sum());j=np.where(np.diff(r['sec'],prepend=r['sec'][0])>5400,q,0);r['i']=q-np.maximum.accumulate(j)   # 週末・祝日の空きからの経過(行数)
    return dict(n=len(q),**r)
@njit(cache=True)
def run(t,a,b,T,D,S,P,X,delay,hold,sp,sl,real,serial):
    """T 判断の時刻(ms) D 向き S 損切り幅 P 利確幅(0=なし) X 最長保有(ms)。1件ずつ順番に持つ(serial)。戻り: 入り時刻, 出時刻, 損益(0.001$), 理由(1損切り2利確3時間4週末), 最大逆行, 向き, 合図番号"""
    n=len(t);o=np.zeros((len(T),8));c=0;free=-1
    for i in range(len(T)):
        if serial and T[i]<free: continue
        j=np.searchsorted(t,T[i]+delay)
        if j>=n or t[j]-T[i]>delay+5000: continue
        d=D[i];m=(a[j]+b[j])/2.0
        e=(a[j] if d>0 else b[j])+d*sl if real else m+d*(sp/2.0+sl)
        r=0;w=0.0;k=j;q=0.0
        while True:
            k+=1
            if k>=n or t[k]-t[k-1]>5400000: k-=1;r=4
            v=(b[k] if d>0 else a[k])-d*sl if real else (a[k]+b[k])/2.0-d*(sp/2.0+sl)
            q=d*(v-e)
            if q<w: w=q
            if r==4: break
            if t[k]-t[j]<hold: continue
            if q<=-S[i]: r=1;break
            if P[i]>0 and q>=P[i]: r=2;break
            if t[k]-t[j]>=X[i]: r=3;break
        z=o[c];z[0]=t[j];z[1]=t[k];z[2]=q;z[3]=r;z[4]=w;z[5]=d;z[6]=i;z[7]=S[i];c+=1;free=t[k]
    return o[:c]
_E=None
def stops(ts):
    """新規を止める時刻(UTCミリ秒): 指標の60分前〜30分後(R14)、UTC 00:00〜00:03(N16)。"""
    global _E
    if _E is None:
        import events
        x=pd.DatetimeIndex(events.events().t)-pd.Timedelta(hours=7);_E=np.sort(x.tz_localize('America/New_York').tz_convert('UTC').tz_localize(None).values.astype('datetime64[ms]').astype(np.int64))
    o=(ts%86400000)<=180000
    i=np.searchsorted(_E,ts-1800000);nx=_E[np.minimum(i,len(_E)-1)]
    return o|((nx-3600000<=ts)&(ts<=nx+1800000))
