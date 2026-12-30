"""Seeds, pair by pair, from the pair's own behaviour. ~80 features each hour; an EVENT = feature enters its own top/bottom 5% (rolling 60 days, past only). What did THIS pair do in the next 4h / 24h / 72h?
Contexts: all, Asia, London, NY, day before same/opposite, quiet/wild pair, fear rising/falling. No stop, no target: raw behaviour, cost shown separately. Control: forward moves shifted by whole weeks (8 versions)."""
import sys;sys.argv=['states.py','60'];import labs0
from states import *
F={};D24=c-sh(c,24);a4=lambda k:(c-sh(c,k))/A;lcd=v8;q_=lambda x:np.repeat(np.asarray(x,float)[:,None],28,1)
for k in(1,4,24,120,480):F[f'own move {k}h']=a4(k)
for n,x in(('yesterday high','H1'),('yesterday low','L1'),('last week high','WH'),('last week low','WL'),('today open','O0'),('month open','MO0'),('week open','WO0')):F['distance to '+n]=(c-dt[x])/A
h24,l24=D_(h).rolling(24,min_periods=12).max().to_numpy(),D_(l).rolling(24,min_periods=12).min().to_numpy();F['place in 24h range']=(c-l24)/(h24-l24+1e-12);F['24h range size']=(h24-l24)/A;F['5-day range size']=(D_(h).rolling(120,min_periods=48).max()-D_(l).rolling(120,min_periods=48).min()).to_numpy()/A
up_,lo_w=(h-np.maximum(o,c))/A,(np.minimum(o,c)-l)/A;F['wicks, upper minus lower, 1h']=up_-lo_w;F['wicks, upper minus lower, 24h sum']=D_(up_-lo_w).rolling(24).sum().to_numpy();F['straightness 20h']=er;F['skew of hourly moves 5 days']=D_(ch).rolling(120,min_periods=60).skew().to_numpy();F['distance to round number']=((c/gr_+.5)%1-.5)*gr_/A if (gr_:=np.where(np.median(c,0)>20,1.,.01)) is not None else 0
F['hours since 5-day high minus low']=(D_(h).rolling(120).apply(lambda x:119-np.argmax(x),raw=True)-D_(l).rolling(120).apply(lambda x:119-np.argmin(x),raw=True)).to_numpy();F['asia move']=np.nan_to_num((AS(b)[3]-AS(b)[2])/A,nan=np.nan);F['speed-up: 4h against 24h']=a4(4)-a4(24)/6;F['rsi']=osc(np.maximum(ch,0),np.maximum(-ch,0));F['distance to 200h average']=(c-e200)/A;F['volatility 24h over 20 days']=(D_(np.abs(ch)).rolling(24).mean()/D_(np.abs(ch)).rolling(480,min_periods=120).mean()).to_numpy()
rv=b.v/np.where(b.vn>0,b.vn,np.nan);F['volume against normal']=rv;F['signed volume 24h']=(D_(np.sign(ch)*b.v).rolling(24).sum()/D_(b.v).rolling(24).sum()).to_numpy();F['volume push without move']=rv/(np.abs(c-o)/atr_+.3)*np.sign(c-o);F['price up on falling volume 24h']=a4(24)-3*F['signed volume 24h'];F['distance to 5-day volume price']=(c-vw)/A
for k,n in((4,'4h'),(24,'24h')):
    z_=stg(k);F[f'base currency strength {n}']=z_[:,B1];F[f'quote currency strength {n}']=z_[:,B2];F[f'base minus quote pull {n}']=np.abs(z_[:,B1])-np.abs(z_[:,B2])
    for j,x in enumerate(CC):F[f'{x} moved {n}']=q_(z_[:,j])
F['spread of all currencies 24h']=q_(stg(24).std(1));wd=lambda s:q_(np.asarray(s.reindex(lf27.L.index).ffill(limit=5),float)[dk][b.d]);mk_=lf27.mk
for n,s in {'VIX change 1 day':np.log(lf27.vx).diff(),'VIX change 5 days':np.log(lf27.vx).diff(5),'VIX level':lf27.vx,'US stocks 1 day':np.log(mk_.ndx).diff(),'US stocks 5 days':np.log(mk_.ndx).diff(5),'Nikkei 5 days':np.log(mk_.nik).diff(5),'oil 1 day':np.log(mk_.oil).diff(),'oil 5 days':np.log(mk_.oil).diff(5),'credit spread 5 days':mk_.hy.diff(5),'US 10y yield 5 days':lf27.Y10['USD'].diff(5),'US 2y yield 1 day':lf27.yy['USD'].diff(),'Japan 10y yield 5 days':lf27.Y10['JPY'].diff(5)}.items():F[n]=wd(s)
for n,x in {'yield gap change 5 days':lf27.dy(lf27.yy,5),'yield gap change 20 days':lf27.dy(lf27.yy,20),'10y gap change 5 days':lf27.dy(lf27.Y10,5),'month stretch':lf27.m(20),'3-month stretch':lf27.m(60),'move not explained by yields':lf27.resid(20),'funds position change':lf27.cl-lf27.cl.shift(5),'funds position extreme':lf27.pct(lf27.cl),'managers position change':lf27.ca-lf27.ca.shift(5)}.items():F[n]=daily(x)
nf=list(F);X=np.stack([np.asarray(F[k],float) for k in nf],2);X[~np.isfinite(X)]=np.nan
yd=np.sign(sh(D24,1));qv=F['volatility 24h over 20 days'];vd_=F['VIX change 5 days'];hr=b.SM;CT={'all':np.ones((b.n,28),bool),'Asia':q_((hr>60)&(hr<=540))>0,'London':q_((hr>540)&(hr<=900))>0,'NY':q_((hr>900)&(hr<=1320))>0,'day before up':yd>0,'day before down':yd<0,'pair quiet':qv<.8,'pair wild':qv>1.2,'fear rising':vd_>.03,'fear falling':vd_<-.03};CX=np.stack(list(CT.values()),2)
HZ=(4,24,72);LO_=np.log(OB);fw=np.full((b.n,28,3),np.nan);AO=A/c
for i,k in enumerate(HZ):fw[:-k-1,:,i]=(LO_[k+1:]-LO_[1:-k])/AO[:-k-1]
fw=np.clip(fw,-4,4);SHF=[0]+[k*120 for k in(3,6,9,13,17,21,26,31)]
@njit(cache=True)
def ev(tail,CX,fw,qt,HZ,SHF,okb):
    T,nt=tail.shape;nc=CX.shape[1];o=np.zeros((nt,nc,3,len(SHF),4,3))
    for f in range(nt):
        for x in range(nc):
            for z in range(3):
                last=-10**9
                for t in range(1,T-75):
                    if not(tail[t,f] and CX[t,x] and okb[t+1]) or t-last<max(HZ[z],12):continue
                    last=t
                    for s in range(len(SHF)):
                        y=fw[(t+SHF[s])%(T-80),z]
                        if y==y:o[f,x,z,s,qt[t],0]+=1;o[f,x,z,s,qt[t],1]+=y;o[f,x,z,s,qt[t],2]+=y*y
    return o
if __name__=='__main__':
    qt=((lv.mon[b.st]-1)//3).astype(np.int64);out=np.zeros((28,2*len(nf),len(CT),3,len(SHF),4,3),np.float32);TL=np.zeros((28,b.n,2*len(nf)),bool)
    for p in range(28):
        x=D_(X[:,p]);hi=x.rolling(1440,min_periods=240).quantile(.95).shift().to_numpy();lw=x.rolling(1440,min_periods=240).quantile(.05).shift().to_numpy();x=x.to_numpy();on=np.concatenate([x>hi,x<lw],1);on[1:]&=~on[:-1]|(np.arange(1,b.n)%24==0)[:,None];TL[p]=on;out[p]=ev(on,CX[:,p],fw[:,p],qt,np.array(HZ),np.array(SHF),~bad)
    pd.to_pickle(dict(o=out,nf=nf,ct=list(CT),T=TL,CX=CX,fw=fw,A=A/PIP,t=M.t[b.st],bad=bad,cost=costA),S+'/seeds.pkl');print(YEAR,len(nf),out.shape)
