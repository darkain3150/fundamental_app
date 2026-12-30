"""Portfolio runs for rule families built from the findings. Sizing by strength gap = Sz."""
from feat import *
import engz
def ctx(cost=1.,swap=.04):
    M=mkt(sp_mult=cost);F,E=build(M);M.sw={2026:np.full((2,28),-swap/365)};X=np.nan_to_num(np.nanmean(np.array([F['gap480'],F['idx20']]),0));return M,F,E,X
def sig(M,F,E,X,mode,thr,quiet,tim,size):
    """unwind: against the 20d gap; trend: with it; short: with the 3d gap"""
    n=len(X);b=X if mode!='short' else np.nan_to_num(F['gap72']);d=np.sign(b)*(np.abs(b)>thr)*(-1 if mode=='unwind' else 1)
    if quiet=='range':d=np.where(E['range120']<.95,d,0)
    if quiet=='disp':d=np.where(E['disp72']<.85,d,0)
    s3=np.nan_to_num(F['gap72'])
    if tim=='flow':d=np.where(s3*d>0,d,0)
    if tim=='dip':d=np.where(F['chan_pos48']*d<-.5,d,0)
    if tim=='break':d=np.where(F['micro_break']*d>0,d,0)
    if tim=='fib':d=np.where(F['fib_zone']*d>0,d,0)
    d=np.nan_to_num(d);d[:24]=0;a=np.abs(b);z=np.ones_like(a) if size=='flat' else np.clip(a/2.2,.5,1.6) if size=='more' else np.clip(2.2/np.maximum(a,.1),.5,1.6);return d,a,z
MG=dict(single=[1.5,0,99,1,0,0,0,120,1,24],single_wide=[2.5,0,99,1,0,0,0,120,1,24],trail=[1.5,2.,99,1,0,0,0,120,1,24],pyr=[1.5,2.,.5,4,0,0,0,120,.6,24],pyr_part=[1.5,2.,.5,4,1.,.5,0,120,.6,24],part=[1.5,0,99,1,1.,.5,0,120,1,24],dip_add=[2.,0,-.5,3,1.5,.5,0,120,.6,24],tight=[.75,1.5,.5,3,0,0,0,72,.6,12])
def run(M,sgs,cfgs,k=.05,rmax=.0105,cap=.021,ccap=.021,fri=True,reset=True,only=None,E0=1e7):
    Sd,Sc,Sz=[np.array([s[i] for s in sgs]).astype(float) for i in range(3)];C_=np.array(cfgs,float);R=[];L=[];ex=np.zeros(len(M.t));lv=M.real if only is None else np.tile(only,(len(M.t),1));bal=E0
    for m in range(len(M.ms)):
        if reset:bal=E0
        lg=np.zeros((60000,8));st=bal;bal,mn,wd,mr,ne,nl,mp=engz.sim(M.o,M.h,M.l,M.c,M.hb,M.day.astype(np.int64),M.day.astype(np.int64),M.nite.astype(np.int64),M.fri if fri else np.zeros_like(M.fri),M.bad,M.sp,M.sl,M.sw[2026],M.jc,Sd,Sc,Sz,M.AT,C_,M.b[m],M.b[m+1],bal,E0,k,rmax,cap,ccap,.035,.93,1.15,M.b1,M.b2,lv,lg,ex)
        assert nl<60000;L.append(lg[:nl]);R.append((M.ms[m],bal/st-1,mn/E0,wd,mr/E0,nl,mp));bal=min(bal,E0)
    return pd.DataFrame(R,columns=['m','ret','min_eq','wd','risk','n','maxpos']),np.vstack(L)
def st(M,l):
    if not len(l):return 0,0,0
    p=(l[:,2]%28).astype(int);x=l[:,4]/M.pip[p];return x.mean(),100*(x>0).mean(),len(x)/9
