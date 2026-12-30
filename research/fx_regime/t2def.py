"""Time & shape: fixes, session opens, hour drift, prior daily candle -> today's wick (thrust), used-up range, weekend gap"""
from lv import *;import itertools
from scipy.stats import norm
Dy=hl(np.ones(N,bool));O,H,L,C_=[np.where(ddow[:,None]<5,x,np.nan) for x in(Dy[2],Dy[0],Dy[1],Dy[3])];sh=lambda x,k=1:np.vstack([np.full((k,28),np.nan),x[:-k]]);A=AD
res=[]
def test(fam,name,q,p,D,cfg=((.5,0.,0),(1.,0.,0),(.5,2.,0),(1.,0.,288*2),(.5,0.,48),(1.,0.,48),(1.,0.,24)),both=True):
    q,p,D=np.asarray(q,int),np.asarray(p,int),np.asarray(D,float);k=(D!=0)&~np.isnan(D)&(q<N-2);q,p,D=q[k],p[k],D[k]
    if len(q)<60:return
    for f in((1,-1) if both else (1,)):
        for st_,tp,h in cfg:
            x=out(q,p,f*D,st_,tp,h);R=x/(st_*AT5[q,p]);g=~np.isnan(R);r=R[g];w=wkid[q][g];m=mon[q][g];pp=x[g]/M.pip[p[g]]
            if len(r)<60:continue
            res.append((fam,name,'as' if f>0 else 'opp',st_,tp,h,len(r)/9,r.mean(),stat(r,w),r[m<=5].mean(),r[m>5].mean(),pp[pp>0].mean() if (pp>0).any() else 0,pp[pp<=0].mean() if (pp<=0).any() else 0,100*(pp>0).mean()))
def at(mask):r=first(mask);ok=(r<D1)&(ddow<5);return r,ok
grid=lambda r,ok:(np.repeat(r[ok],28),np.tile(np.arange(28),ok.sum()))
def mv(r0,r1):return (M.o[np.minimum(r1,N-1)]-M.o[np.minimum(r0,N-1)])/A
# 3 daily candle -> today's wick. State from yesterday; buy the early dip below today's open (thrust-up expectation), mirror for sells
b_=C_-O;rg=H-L;up=(np.minimum(O,C_)-L)/rg;dn_=(H-np.maximum(O,C_))/rg;cl=(C_-L)/rg;bd=np.abs(b_)/rg
S1=lambda z:sh(np.nan_to_num(z))
ma=pd.DataFrame(C_).rolling(5).mean().to_numpy();H1_,L1_=sh(H),sh(L)
ST=dict(any_candle=np.sign(b_),big_body=np.sign(b_)*(bd>.6),marubozu=np.sign(b_)*(bd>.75),close_near_extreme=np.where(cl>.85,1,np.where(cl<.15,-1,0)),lower_wick=np.where((up>.5),1,np.where(dn_>.5,-1,0)),wick_and_body=np.where((up>.35)&(b_>0),1,np.where((dn_>.35)&(b_<0),-1,0)),engulf=np.where((b_>0)&(C_>H1_),1,np.where((b_<0)&(C_<L1_),-1,0)),inside=np.sign(b_)*((H<H1_)&(L>L1_)),sweep_prevday=np.where((L<L1_)&(C_>L1_)&(b_>0),1,np.where((H>H1_)&(C_<H1_)&(b_<0),-1,0)),three_day=np.sign(C_-sh(C_,3)),above_ma5=np.sign(C_-ma),wide=np.sign(b_)*(rg>1.4*A),narrow=np.sign(b_)*(rg<.6*A),two_same=np.where(np.sign(b_)==np.sign(sh(b_)),np.sign(b_),0))
@njit(cache=True)
def dip(h,l,c,o,at,dirn,s0,s1,depth,mode,out_):
    "mode0: price depth*ATR against bias from day open -> enter; mode1: after that depth, wait for M5 close back through the open (wick formed)"
    n=0
    for d in range(len(s0)):
        for p in range(c.shape[1]):
            D=dirn[d,p]
            if D==0 or np.isnan(D) or np.isnan(at[d,p]) or s0[d]>=s1[d]:continue
            O=o[s0[d],p];hit=False
            for q in range(s0[d]+1,s1[d]-1):
                y=l[q,p] if D>0 else h[q,p]
                if D*(y-O)<=-depth*at[d,p]:
                    if mode==0:out_[n,0]=q+1;out_[n,1]=p;out_[n,2]=D;n+=1;break
                    hit=True
                if hit and D*(c[q,p]-O)>0:out_[n,0]=q+1;out_[n,1]=p;out_[n,2]=D;n+=1;break
    return out_[:n]
