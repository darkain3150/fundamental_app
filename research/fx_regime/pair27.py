"""Entry and exit as ONE thesis: get in when the reason is strong, get out when that same reason is gone (used up, or proved wrong). No stop distance, no fixed holding time, no monthly target.
The pairing is tested by breaking it on purpose:
 own    = each trade leaves when its own reason ends
 mixed  = same entries, but the holding times are dealt out to the wrong trades (same average holding time)
 fixed  = same entries, every trade held for the average time (a rule pasted on)
 shift  = whole signal moved by many weeks against prices (no information at all)
own-mixed = value of the pairing, mixed-shift = value of the entry alone. 28 pairs, daily fixings 1999-2026-09, entered at the fixing after the decision; 3bp round trip, true interest gap, 1.5%/yr markup."""
import sys;from lf27 import *;from numba import njit
from base import PAIRS,B1,B2
g=lambda x:x.to_numpy()[:,B1]-x.to_numpy()[:,B2];lp=g(L);dl=np.diff(lp,axis=0,prepend=lp[:1]);sd=pd.DataFrame(dl).rolling(60,min_periods=40).std().to_numpy();car=np.nan_to_num(g(R3.ffill()))/100/365;dd=np.r_[pd.Series(ix).diff().dt.days.to_numpy()[1:],1.]
def nrm(a,k=750):a=pd.DataFrame(a);return (a/((a**2).rolling(k,min_periods=250).mean()**.5+1e-12)).to_numpy()
G=lambda x:nrm(g(x));st20=G(m(20));tr60=G(m(60));y20=G(dy(yy,20));y60=G(dy(yy,60));rs=G(resid(20));cr=G(R3);cw=G(pct(cl));va=G(p250);oil=nrm(np.outer(np.log(mk.oil/mk.oil.shift(20)).to_numpy(),np.array([0,-.5,0,0,-1,1,0,0])[B1]-np.array([0,-.5,0,0,-1,1,0,0])[B2]))
vj=np.repeat(vz.to_numpy()[:,None],28,1);cand=G(z(-m(20))+z(R3)+z(-resid(20)).fillna(0));hav=nrm(g(beta.mul(vz,axis=0)));q5=G(m(5));T,F=np.ones_like(st20,bool),np.zeros_like(st20,bool)
# thesis: (strength with sign = side, extra condition to get in, what proves it wrong while holding [function of side])
X={'candidate score of last report':(cand,T,lambda s:F),
'stretch unwinds; wrong once yields justify it':(-st20,np.sign(y20)!=np.sign(st20),lambda s:s*y20<-1),
'price ran past yields; until gap is closed':(-rs,T,lambda s:F),
'rate repricing; until repricing reverses':(y20,T,lambda s:F),
'trend with yields; wrong once yields leave':(tr60,np.sign(y60)==np.sign(tr60),lambda s:s*y60<0),
'carry in calm; wrong once fear jumps':(cr,vj<0,lambda s:vj>.15),
'crowded funds; until crowd has left':(-cw,T,lambda s:F),
'crowd turning; wrong if trend resumes':(-cw,np.sign(q5)==np.sign(-cw),lambda s:s*tr60<-1.5),
'cheap for years, turning; wrong if turn fails':(-va,np.sign(tr60)==np.sign(-va),lambda s:s*tr60<0),
'oil move reaches currencies; until oil reverses':(oil,T,lambda s:F),
'fear pushed havens; until fear is gone':(hav,T,lambda s:F)}
@njit(cache=True)
def trades(x,ok,wl,ws,thr,out,first):
    n,K=x.shape;I=[];J=[];P=[];D=[]
    for k in range(K):
        s=0;i0=0
        for t in range(first,n-2):
            v=x[t,k]
            if s!=0 and (np.isnan(v) or s*v<=out or (wl[t,k] if s>0 else ws[t,k])):I.append(i0);J.append(t+1);P.append(k);D.append(s);s=0
            elif s==0 and ok[t,k] and abs(v)>thr and not (np.sign(v)==np.sign(x[t-1,k]) and abs(x[t-1,k])>thr) and not (wl[t,k] if v>0 else ws[t,k]):s=1 if v>0 else -1;i0=t+1
    return np.array(I),np.array(J),np.array(P),np.array(D)
cs=np.vstack([np.zeros((1,28)),np.nancumsum(np.nan_to_num(car*dd[:,None]),0)]);cd=np.r_[0,np.cumsum(dd)]
def res(i,j,p,d):
    "net result in daily-volatility units; and as log return"
    r=d*(lp[j,p]-lp[i,p])+d*(cs[j,p]-cs[i,p])-.015*(cd[j]-cd[i])/365-3e-4;return r/sd[i-1,p],r
mo=np.asarray(ix.year*12+ix.month);yr=np.asarray(ix.year);N=len(ix);rng=np.random.default_rng(0)
def tt(v,i):
    if len(v)<20:return np.nan,np.nan
    b=np.bincount(mo[i]//3-mo[0]//3,v);b=b[b!=0];return v.mean(),b.sum()/np.sqrt((b**2).sum())
px=None;f0=760
if __name__=='__main__':
    thr=float(sys.argv[1]);Z=[]
    for n,(x,ok,wr) in X.items():
        i,j,p,d=trades(x,ok&~np.isnan(x),wr(1),wr(-1),thr,0.,f0);k=~np.isnan(sd[i-1,p])&~np.isnan(lp[i,p])&~np.isnan(lp[j,p]);i,j,p,d=i[k],j[k],p[k],d[k];h=j-i;own,lr=res(i,j,p,d)
        mix=np.zeros(len(i));c=np.zeros(len(i));R_=200
        for _ in range(R_):
            q=h[rng.permutation(len(h))];mix+=res(i,np.minimum(i+q,N-1),p,d)[0]/R_
        fx=res(i,np.minimum(i+int(round(h.mean())),N-1),p,d)[0]
        for a,b,w in((2002,2023,'<=2023'),(2024,2026,'2024-26')):
            u=(yr[i]>=a)&(yr[i]<=b);m0,t0=tt(own[u],i[u]);sh_=[]
            for s in range(130,N-f0-400,97):
                ii=(i[u]-f0+s)%(N-f0-300)+f0;jj=np.minimum(ii+h[u],N-1);v=res(ii,jj,p[u],d[u])[0];sh_.append(np.nanmean(v))
            sh_=np.array(sh_);e=np.exp(lp[i,p][u]);pip=lr[u]*e/np.where(e>20,.01,.0001);Z.append([n,w,u.sum()/((b-a+1)*12 if a<2024 else 33),h[u].mean(),(own[u]>0).mean()*100,pip[pip>0].mean() if u.any() else np.nan,pip[pip<=0].mean() if u.any() else np.nan,m0,t0,mix[u].mean(),fx[u].mean(),sh_.mean(),m0-mix[u].mean(),tt((own-mix)[u],i[u])[1],mix[u].mean()-sh_.mean(),(sh_>=m0).mean()])
    pd.set_option('display.width',250);print('threshold',thr);print(pd.DataFrame(Z,columns='thesis yrs n/mo days win pip+ pip- own t mixed fixed shift pairing t_pair entry p'.split()).round(2).to_string(index=False))
