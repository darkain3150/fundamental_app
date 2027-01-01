"""FXの準備と採点。金と同じ30分の節目(選ぶ期間だけ)に通貨をそろえる。決めごとは README.md。
持ち高 w[節目,通貨] は「その通貨を買い、ドルを売る」量(1=口座の資金と同じ額)。列は CUR の順"""
import os,sys,glob,numpy as np,pandas as pd
from numba import njit
W=os.environ['XAU_WORK'].rstrip('/')+'/';CUR='EUR JPY GBP AUD CAD CHF NZD'.split();PAIR='eurusd usdjpy gbpusd audusd usdcad usdchf nzdusd'.split();INV=np.array([0,1,0,0,1,1,0],bool);PIP=np.array([1e-4,1e-2]+[1e-4]*5);YR=252**.5
RATE=dict(USD='DFF',EUR='IR3TIB01EZM156N',JPY='IR3TIB01JPM156N',GBP='IR3TIB01GBM156N',AUD='IR3TIB01AUM156N',CAD='IR3TIB01CAM156N',CHF='IR3TIB01CHM156N',NZD='IR3TIB01NZM156N')
def raw(c,years):
    Z=[np.load(f'{W}fxm5/{c}_{y}.npz') for y in years];t=np.concatenate([z['t'] for z in Z]);b=np.concatenate([z['b'] for z in Z]);a=np.concatenate([z['a'] for z in Z]);assert (np.diff(t)>0).all();k=keep(t,b,a);return t[k],b[k],a[k]
def keep(t,b,a):
    """休場を除く: 金曜17時〜日曜17時(ニューヨーク)と、気配がまったく動かない足が6本(30分)以上続く所(W085)"""
    L=pd.to_datetime(t*60000,unit='ms',utc=True).tz_convert('America/New_York');d,h=L.dayofweek.values,L.hour.values;wk=((d==4)&(h>=17))|(d==5)|((d==6)&(h<17))
    f=(b[:,1]==b[:,2])&(a[:,1]==a[:,2])&np.r_[False,(b[1:,3]==b[:-1,3])&(a[1:,3]==a[:-1,3])];g=np.cumsum(~f);c=np.bincount(g);return ~wk&~(f&(c[g]>6))
def fred(s,lag):
    d=pd.read_csv(f'{W}fxd/{s}.csv',names=['d','v'],header=0);d['v']=pd.to_numeric(d.v,errors='coerce');d=d.dropna();return (pd.to_datetime(d.d)+pd.Timedelta(days=lag)).values.astype('datetime64[ms]').astype('int64'),d.v.values
def asof(t,v,ms): i=np.searchsorted(t,ms,'right')-1;return np.where(i>=0,v[np.maximum(i,0)],np.nan)
class Box:
    def __init__(s,side):
        """side: 'A'=2006〜2014年、'B'=2015〜2021年と2023〜2024年"""
        Z=np.load(W+'mine/'+('lex_past.npz' if side=='A' else 'lex_select.npz'));s.ms=Z['ms'];s.b=Z['b'];s.day=Z['day'];s.st=Z['st'].astype(bool);n=len(s.ms);yrs=range(2005,2015) if side=='A' else range(2014,2025)
        s.t,s.c,s.O,s.X,s.cost,s.live=[],[],np.zeros((n,7)),np.zeros((n,7)),np.zeros((n,7)),np.zeros((n,7),bool);s.spr={}
        nt=s.ms//60000;ny=pd.to_datetime(s.ms,unit='ms').year.values
        for j,c in enumerate(PAIR):
            t,b,a=raw(c,yrs);mo,mc,sp=(b[:,0]+a[:,0])/2,(b[:,3]+a[:,3])/2,a[:,0]-b[:,0];i=np.searchsorted(t,nt);ok=(i<len(t));k=np.minimum(i,len(t)-1);ok&=(t[k]==nt);p=np.maximum(k-1,0)
            o=np.where(ok,mo[k],mc[p]);yr=pd.to_datetime(t*60000,unit='ms').year.values;q={y:np.quantile(sp[yr==y],.9) for y in np.unique(yr)};s.spr[c]={y:(np.median(sp[yr==y])/PIP[j],q[y]/PIP[j]) for y in q}
            s.cost[:,j]=(np.maximum(np.where(ok,sp[k],0),np.array([q.get(y,np.nan) for y in ny]))/2+.5*PIP[j])/o;g=-1 if INV[j] else 1;s.O[:,j]=g*np.log(o);s.X[:,j]=g*np.log(mc[p]);s.live[:,j]=ok;s.t.append(t);s.c.append(g*np.log(mc))
        same=np.r_[s.b[1:]==s.b[:-1],False];s.dO=np.where(same[:,None],np.r_[s.O[1:],s.O[-1:]]-s.O,0.);s.r0=s.dO
        L=pd.to_datetime(s.ms,unit='ms',utc=True);s.ny=L.tz_convert('America/New_York');s.utc=L;nyd=((s.ny+pd.Timedelta(hours=7)).tz_localize(None).normalize().values.astype('datetime64[D]')).astype(int);s.nyd=nyd;s.act=((s.ny+pd.Timedelta(hours=4)).tz_localize(None).normalize().values.astype('datetime64[D]')).astype(int)
        gap=np.where(same,np.r_[nyd[1:],nyd[-1]]-nyd,0);gap=np.where(gap>0,gap,0);us=asof(*fred(RATE['USD'],1),s.ms);s.rate=np.c_[us,np.stack([asof(*fred(RATE[c],60),s.ms) for c in CUR],1)];s.fin=(s.rate[:,1:]-us[:,None])/100/365*gap[:,None]
        ud,s.di=np.unique(s.day,return_inverse=True);s.nd=len(ud);s.ud=ud;s.wk=(ud+3)%7<5;s.db=np.zeros(s.nd,int);s.db[s.di]=s.b;s.P=[s.wk&(s.db==i) for i in range(int(s.b.max())+1)]
        # 日ごとの終値(ニューヨーク17:00で区切る)と、60日の揺れ。その日が終わった後から使う
        D=[]
        for j in range(7): k=(pd.to_datetime(s.t[j]*60000,unit='ms',utc=True).tz_convert('America/New_York')+pd.Timedelta(hours=7)).tz_localize(None).normalize();x=pd.Series(s.c[j],index=k).groupby(level=0).last();D.append(x[x.index.dayofweek<5])
        s.D=pd.concat(D,axis=1,keys=CUR);s.V=s.D.diff().rolling(60,min_periods=40).std();s.Dt=(s.D.index.values.astype('datetime64[D]')).astype(int)
        s.vol=s.daily(s.V.values)
    def daily(s,v):
        """日ごとの値(17時締め)を、20時(ニューヨーク)以降の節目へ。17〜19時は気配が数倍に広がるため。v: [日,…]"""
        i=np.searchsorted(s.Dt,s.act,'left')-1;o=np.full((len(s.ms),)+v.shape[1:],np.nan);m=i>=0;o[m]=v[i[m]];return o
    def account(s,w,cost=1.,recv=0.,parts=False):
        """費用後の日ごとの損益(資金に対する割合)。取引できない節目では持ち高を変えない"""
        g,k,f=np.zeros((s.nd,7)),np.zeros((s.nd,7)),np.zeros((s.nd,7));pay(np.nan_to_num(w),s.dO,s.cost*cost,s.fin,s.live&~s.st[:,None],s.b,s.di,recv,g,k,f);return (g,k,f) if parts else (g-k+f).sum(1)
    def sr(s,y): return [round(float(y[p].mean()/(y[p].std()+1e-15)*YR),2) for p in s.P]+[round(float(y[s.wk].mean()/(y[s.wk].std()+1e-15)*YR),2)]
@njit(cache=True)
def pay(w,dO,cost,fin,live,b,di,recv,g,k,f):
    q=np.zeros(w.shape[1])
    for i in range(len(w)):
        d=di[i]
        for j in range(w.shape[1]):
            if i and b[i]!=b[i-1]: q[j]=0.
            p=w[i,j] if live[i,j] else q[j]
            if p!=q[j]: k[d,j]+=cost[i,j]*abs(p-q[j])
            h=p*fin[i,j];g[d,j]+=p*dO[i,j];f[d,j]+=h if h<0 else h*recv;q[j]=p
@njit(cache=True)
def band(w,h):
    """目標から h 以上離れた時だけ、端まで動かす"""
    o=np.zeros_like(w)
    for j in range(w.shape[1]):
        p=0.
        for i in range(len(w)):
            t=w[i,j];a=h[i,j]
            if t==0: p=0.
            elif p<t-a: p=t-a
            elif p>t+a: p=t+a
            o[i,j]=p
    return o
