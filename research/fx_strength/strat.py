"""Currency strength + trend filter -> direction/score per closed H1 bar."""
import numpy as np,pandas as pd,eng,data
from panel import CC,PAIRS
def adx(h,l,c,n=14):
    a=1/n;H,L,Cc=[pd.DataFrame(x) for x in (h,l,c)];u=H.diff();d=-L.diff();p=u.where((u>d)&(u>0),0.);m=d.where((d>u)&(d>0),0.);tr=np.maximum(H-L,np.maximum((H-Cc.shift()).abs(),(L-Cc.shift()).abs()))
    w=lambda x:x.ewm(alpha=a,adjust=False).mean();T=w(tr);P,M=100*w(p)/T,100*w(m)/T;return w(100*(P-M).abs()/(P+M).replace(0,np.nan)).fillna(0).to_numpy(),P.to_numpy(),M.to_numpy()
class Sig:
    def __init__(s,M):
        s.M=M;s.lc=np.log(M.H['c']);s.vol=M.AT/M.H['c'];s.tf={}
        g=(M.HT.normalize().asi8 if False else 0)
        for tf in (1,4,24):
            b=M.HT.floor(f'{tf}h') if tf<24 else M.HT.normalize();st=np.flatnonzero(np.r_[True,b[1:]!=b[:-1]]);en=np.append(st[1:],len(b))-1
            h,l,c=np.maximum.reduceat(M.H['h'],st),np.minimum.reduceat(M.H['l'],st),M.H['c'][en]
            X=pd.DataFrame(c);f,m=X.ewm(span=20,adjust=False).mean().to_numpy(),X.ewm(span=50,adjust=False).mean().to_numpy();A,P,N=adx(h,l,c)
            ma=np.where((c>f)&(f>m),1,np.where((c<f)&(f<m),-1,0));dx=np.where((A>20)&(P>N),1,np.where((A>20)&(N>P),-1,0));pull=np.where((f>m)&(c<=f),1,np.where((f<m)&(c>=f),-1,0))
            # value known only once the TF bar is complete: at H1 index i use the last TF bar whose end <= i
            k=np.searchsorted(en,np.arange(len(b)),side='right')-1
            s.tf[tf]={n:np.where(k[:,None]>=0,v[np.maximum(k,0)],0) for n,v in (('ma',ma),('adx',dx),('pull',pull),('both',np.where(ma==dx,ma,0)),('none',None)) if v is not None}
    def strength(s,L):
        r=np.full_like(s.lc,np.nan);r[L:]=s.lc[L:]-s.lc[:-L];z=r/(s.vol*(L/24)**.5);M=s.M;S=np.zeros((len(z),8))
        for p in range(28):S[:,M.b1[p]]+=z[:,p]/7;S[:,M.b2[p]]-=z[:,p]/7
        return S
    def dirs(s,L,n,flt,tf):
        S=s.strength(L);M=s.M;rk=np.where(np.isnan(S),3.5,np.argsort(np.argsort(-np.nan_to_num(S),axis=1),axis=1));a,b=rk[:,M.b1],rk[:,M.b2]
        d=np.where((a<n)&(b>=8-n),1,np.where((b<n)&(a>=8-n),-1,0));sc=S[:,M.b1]-S[:,M.b2]
        if flt!='none':d=np.where(s.tf[tf][flt]==d,d,0)
        d[:600]=0;return d.astype(float),np.nan_to_num(sc)
    
    def pull(s,Lm,n,Ls,thr,f=None):
        d,sc=s.dirs(Lm,n,'none',4);x=s.strength(Ls);M=s.M;z=np.nan_to_num(x[:,M.b1]-x[:,M.b2]);e=np.where(-d*z>thr,d,0.)
        if f:e=np.where(s.tf[24][f]==-e,0,e)          # daily MA stack must not point the other way
        return e,np.where(e!=0,np.abs(z),0)

    def fade(s,Ls,n,thr):
        d,sc=s.dirs(Ls,n,'none',4);return np.where(np.abs(sc)>thr,-d,0.),np.abs(sc)
def run(M,sigs,cfgs,m0,m1,reset=True,k=.03,rmax=.0105,cap=.021,ccap=.021,live=None,logn=60000,fri=True,E0=1e7):
    """sigs: list of (dir,score), cfgs same length. One row per month."""
    Sd=np.array([x[0] for x in sigs]);Sc=np.array([x[1] for x in sigs]);C=np.array(cfgs,float);lv=M.real if live is None else live;bal=E0;R=[];Lg=[];ex=np.zeros(len(M.t))
    for m in range(m0,m1):
        if reset:bal=E0
        lg=np.zeros((logn,8));sw=M.sw[int(M.ms[m][:4])];st=bal
        bal,mn,wd,mr,ne,nl,mp=eng.sim(M.o,M.h,M.l,M.c,M.hb,M.day.astype(np.int64),M.day.astype(np.int64),M.nite.astype(np.int64),M.fri if fri else np.zeros_like(M.fri),M.bad,M.sp,M.sl,sw,M.jc,Sd,Sc,M.AT,C,M.b[m],M.b[m+1],bal,E0,k,rmax,cap,ccap,.035,.93,1.15,M.b1,M.b2,lv,lg,ex)
        assert nl<=logn;Lg.append(lg[:nl]);R.append((M.ms[m],bal/st-1,mn/E0,wd,mr/E0,ne,mp,bal/E0));bal=min(bal,E0)
    return pd.DataFrame(R,columns=['m','ret','min_eq','wd','risk','n','maxpos','end']),np.vstack(Lg)
def tstat(M,L):
    p=(L[:,2]%28).astype(int);pips=L[:,4]/M.pip[p];return dict(tr=len(L),pips=pips.mean(),win=100*(L[:,4]>0).mean(),R=(L[:,4]/L[:,6]).mean(),hrs=np.median((L[:,1]-L[:,0])/12))
