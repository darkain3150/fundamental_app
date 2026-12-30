import sys;from v3 import *
w,cst=sys.argv[1],None
def ftref(h0,**k):
    import inspect,v3
    s=inspect.getsource(v3.ft).replace("ok=hr>=1;","ok=hr>=%d;"%h0).replace("range(1,last+1)","range(%d,last+1)"%h0);g=dict(v3.__dict__);exec(s,g);return g['ft'](**k)
def rnd(s,i,sc=1.):return (s[0],s[1]*sc+np.random.default_rng(i).random(s[0].shape)*.01,s[2])
def rep(nm,ss,cs,risk=.01,ns=20,ret=False,**k):
    R=[go3([rnd(s,i) for s in ss],cs,risk,**k) for i in range(ns)];X_=np.array([m.ret for m,_ in R])
    if ret:return X_
    p=np.array([P(l) for _,l in R]).mean(0);print(f'{nm:30s} {100*X_.mean():+.2f}% ({100*X_.mean(1).min():+.1f}..{100*X_.mean(1).max():+.1f})',np.round(100*X_.mean(0),1),f'>=4% {(X_>=.04).sum(1).mean():.1f} pips {p[0]:+.1f}/{p[1]:+.1f} win {p[2]:.1f} n {p[3]:.0f} wd {min(m.wd.min() for m,_ in R):.2%} eq {min(m.min_eq.min() for m,_ in R):.3f} rk {max(m.risk.max() for m,_ in R):.2%}')
if w=='ref':
    for h in(0,1,2,3):
        f=ftref(h);rep(f'FT open ref {h}h risk.3%',[f],[F_(1.)],.003,5);rep(f'FT open ref {h}h risk1%',[f],[F_(1.)],.01,8)
if w=='mix':
    u,f=uw(),ft();rep('v2 only',[u],[U])
    for a,b in((1,.3),(1,.5),(1,.8),(1,1),(.7,.7),(.7,.5),(.5,1),(.5,.5)):
        c=list(U);c[8]=a;rep(f'v2 x{a} + FT x{b}',[u,f],[c,F_(b)])
if w=='final':
    u,f=uw(),ft();rep('FINAL no monthly reset',[u,f],[U,F_(.8)],reset=False);rep('FINAL JPY pairs',[u,f],[U,F_(.8)],only=J);rep('FINAL nonJPY',[u,f],[U,F_(.8)],only=~J);rep('FINAL v2 first priority',[(u[0],u[1]+9,u[2]),f],[U,F_(.8)]);rep('FINAL FT first priority',[u,(f[0],f[1]+9,f[2])],[U,F_(.8)])
if w=='null':
    u,f=uw(),ft();r=[]
    for d in range(5,175,5):r.append(np.mean([go3([rnd(tuple(np.roll(x,24*d,0) for x in s),i) for s in(u,f)],[U,F_(.8)])[0].ret.mean() for i in range(3)]))
    print('both books shifted: mean %.4f max %.4f n %d'%(np.mean(r),max(r),len(r)))
if w=='det':
    u,f=uw(),ft();o=[]
    for i in range(20):
        m,l=go3([rnd(s,i) for s in(u,f)],[U,F_(.8)]);p=(l[:,2]%28).astype(int);o.append(pd.DataFrame(dict(b=l[:,2]//28,x=l[:,4]/M.pip[p],m=mon_[l[:,0].astype(int)] if 0 else np.asarray(M.t.month)[l[:,0].astype(int)],yen=l[:,4]*1,j=J[p],R=l[:,4]/l[:,6],i=i,sess=np.asarray(M.t.hour)[l[:,0].astype(int)])))
    o=pd.concat(o);q=lambda g:pd.Series(dict(n=len(g)/20,W=g.x[g.x>0].mean(),L=g.x[g.x<=0].mean(),win=100*(g.x>0).mean(),avg=g.x.mean(),R=g.R.mean()));print(o.groupby('m').apply(q).round(1).to_string());print(o.groupby('b').apply(q).round(2).to_string());print(o.groupby(['b','j']).apply(q).round(2).to_string());print(o.groupby(['b','sess']).apply(q).round(2).to_string())
