"""Is it the wick, yesterday's direction, or simply the early move? Tie order randomised so pair order cannot flatter the result."""
import sys;from v3 import *;import itertools
w=sys.argv[1]
def early(kind,dips=(.2,.3,.4),h0=1,last=9,minv=.5):
    "signal with today's move; kind: opp (yesterday body opposite) same any wick nowick"
    if kind=='wick':return ft(minv,dips,last=last)
    H=M.H;d=np.asarray(M.HT.normalize());u,di=np.unique(d,return_inverse=True);n=len(u);hr=np.asarray(M.HT.hour);dw=np.asarray(pd.DatetimeIndex(u).dayofweek);g=lambda x,f:getattr(pd.DataFrame(x).groupby(di),f)().to_numpy()
    O,Hh,L,C_=g(H['o'],'first'),g(H['h'],'max'),g(H['l'],'min'),g(H['c'],'last');b=np.sign(C_-O);rg=np.maximum(Hh-L,1e-9);up=(np.minimum(O,C_)-L)/rg;dn=(Hh-np.maximum(O,C_))/rg;wk_=np.where(b>0,up,dn);A=pd.DataFrame(M.AT).groupby(di).first().to_numpy();wd=np.flatnonzero(dw<5);pv=np.zeros(n,int);pv[wd[1:]]=wd[:-1]
    ok=hr>=h0;op=np.full((n,28),np.nan)
    for k in range(n):
        i=np.flatnonzero((di==k)&ok);op[k]=H['o'][i[0]] if len(i) else np.nan
    lo=pd.DataFrame(np.where(ok[:,None],H['l'],np.nan)).groupby(di).cummin().to_numpy();hi=pd.DataFrame(np.where(ok[:,None],H['h'],np.nan)).groupby(di).cummax().to_numpy();V=np.zeros(H['c'].shape);y=b[pv][di];wy=wk_[pv][di]
    for q in dips:
        a=lo<=op[di]-q*A[di];c=hi>=op[di]+q*A[di];s=np.where(a&~c,-1,np.where(c&~a,1,0))
        s=np.where(dict(opp=s*y<0,same=s*y>0,any=s!=0,nowick=(s*y<0)&(wy<.2))[kind],s,0);F1=np.zeros((n,28));
        for h in range(h0,last+1):r=np.flatnonzero(hr==h);F1[di[r]]=np.where(F1[di[r]]==0,s[r],F1[di[r]]);
        # causal carry: signal of the day known so far
        cur_=np.zeros((n,28))
        for h in range(h0,21):
            r=np.flatnonzero(hr==h)
            if h<=last:cur_[di[r]]=np.where(cur_[di[r]]==0,s[r],cur_[di[r]])
            V[r]+=cur_[di[r]]
    V/=len(dips);a=np.abs(V);return np.where(a>=minv,np.sign(V),0),np.full(V.shape,1.5),np.clip(.5+a,.5,1.5)
def rnd(s,seed):return (s[0],1.5+np.random.default_rng(seed).random(s[0].shape)*.01,s[2])
def rep(nm,s,c=F_(1.),risk=.01,ns=12,**k):
    R=[go3([rnd(s,i)],[c],risk,**k) for i in range(ns)];X_=np.array([m.ret for m,_ in R]);p=np.array([P(l) for _,l in R]).mean(0);print(f'{nm:34s} mean {100*X_.mean():+.2f}% (orders {100*X_.mean(1).min():+.1f}..{100*X_.mean(1).max():+.1f})',np.round(100*X_.mean(0),1),f'>=4% {(X_>=.04).sum(1).mean():.1f} pips {p[0]:+.1f}/{p[1]:+.1f} win {p[2]:.1f} n {p[3]:.0f} wd {min(m.wd.min() for m,_ in R):.2%} eq {min(m.min_eq.min() for m,_ in R):.3f}')
if w=='a':
    for k in('wick','nowick','opp','same','any'):rep(k,early(k));rep(k+' risk .3% (cap rarely binds)',early(k),risk=.003,ns=5)
if w=='b':
    for la in(2,3,4,5,6,7,9):rep(f'opp trigger by {la}h',early('opp',last=la),ns=6)
    for la in(3,5,7):rep(f'any trigger by {la}h',early('any',last=la),ns=6);rep(f'wick trigger by {la}h',early('wick',last=la),ns=6)
if w=='c':
    e=early('opp',last=5)
    for dp in((.1,),(.15,),(.2,),(.3,),(.4,),(.5,)):rep(f'opp by5h dip{dp}',early('opp',dp,last=5),ns=6)
    for st_,tr in((.35,0.),(.5,0.),(.75,0.),(1.,0.),(.5,.75),(.5,1.)):rep(f'opp by5h stop{st_} trail{tr}',e,F_(1.,st_,tr),ns=6)
    rep('opp by5h nonJPY',e,ns=6,only=~J);rep('opp by5h JPY',e,ns=6,only=J)
    for h0 in(0,2,3):rep(f'opp open ref {h0}h',early('opp',h0=h0,last=h0+4),ns=6)
