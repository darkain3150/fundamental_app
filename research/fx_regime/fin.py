import sys;from abl import *
w=sys.argv[1] if len(sys.argv)>1 else "";M,F,E,X=ctx(*(float(a) for a in sys.argv[2:4])) if len(sys.argv)>3 else ctx()
def r1(thr=1.8,cp=.5,disp=1.,wait=12,N=1,risk=.01,cc=.021,hold=120,sh=0,hrs='noNY',size='more',only=None,reset=True):
    d,s,z=sig2(M,F,E,X,thr,cp,disp,9.,hrs,size)
    if sh:d,s,z=[np.roll(x,120*sh,0) for x in(d,s,z)]
    return run(M,[(d,s,z)],[[.75,1.5,.5,N,0,0,0,hold,1.,wait]],k=risk*4.76,rmax=risk,ccap=cc,only=only,reset=reset)
def P(l):x=l[:,4]/M.pip[(l[:,2]%28).astype(int)];return x[x>0].mean(),x[x<=0].mean(),100*(x>0).mean(),len(x)/9
NB=[(t,c,d) for t in(1.6,1.8,2.) for c in(.3,.5,.7) for d in(.9,1.,1.1)]
def fam(nm,**k):
    R=np.array([r1(*a,**k)[0].ret for a in NB]);print(f'{nm:30s} mean {100*R.mean():+.2f}% range {100*R.mean(1).min():+.1f}..{100*R.mean(1).max():+.1f}',np.round(100*R.mean(0),1),f'>=4%: {(R>=.04).sum(1).mean():.1f}/9')
if w=='why':
    m,l=r1();p=(l[:,2]%28).astype(int);mo=M.t[l[:,0].astype(int)].month;D=l[:,3];x=l[:,4]/l[:,6]
    for k in(2,5):
        o=[(c,round(sum(x[(mo==k)&(B1[p]==i)&(D==s)])+sum(x[(mo==k)&(B2[p]==i)&(D==-s)]),1),int(((mo==k)&(((B1[p]==i)&(D==s))|((B2[p]==i)&(D==-s)))).sum()),'buy' if s>0 else 'sell') for i,c in enumerate(CC) for s in(1,-1)];print('month',k,'worst currency sides (R,n)',sorted(o,key=lambda a:a[1])[:4])
    for a in(12,48,96):fam(f're-entry wait {a}h',wait=a)
    fam('currency cap 1.4%',cc=.014);fam('3 units',N=3);fam('risk .63%',risk=.0063);fam('risk .8%',risk=.008);fam('risk 1.3%',risk=.013);fam('flat size',size='flat')
if w=='final':
    a={}
    for nm,k in(('FINAL',{}),('no monthly reset',dict(reset=False)),('JPY',dict(only=J)),('nonJPY',dict(only=~J)),('flat size',dict(size='flat'))):
        m,l=r1(**k);a=P(l);print(f'{nm:18s} mean {m.ret.mean():+.2%}',np.round(100*m.ret.to_numpy(),1),f'>=4% {(m.ret>=.04).sum()} pips {a[0]:+.1f}/{a[1]:+.1f} win {a[2]:.1f} n {a[3]:.1f} worst day {m.wd.min():.2%} min eq {m.min_eq.min():.3f} risk {m.risk.max():.2%}')
    m,l=r1();x=l[:,4]/M.pip[(l[:,2]%28).astype(int)];mo=M.t[l[:,0].astype(int)].month
    for k in range(1,10):y=x[mo==k];print(k,f'{y[y>0].mean():+.1f}/{y[y<=0].mean():+.1f} n {len(y)} win {100*(y>0).mean():.1f} avg {y.mean():+.1f}')
    wk=(M.t[l[:,0].astype(int)].normalize()-pd.to_timedelta(M.t[l[:,0].astype(int)].dayofweek,unit='D')).strftime('%m-%d');g=pd.Series(l[:,4]/l[:,6]).groupby(np.asarray(wk)).sum().sort_values(ascending=False);print('weeks',len(g),'positive',(g>0).sum(),'total R',g.sum().round(1),g.head(3).round(1).to_dict(),'gap days',max(np.diff(np.unique(l[:,1]//288))))
if w=='null':
    k=[r1(sh=s)[0].ret.mean() for s in range(5,35)];print('shifted signals: mean %.4f max %.4f real %.4f'%(np.mean(k),max(k),r1()[0].ret.mean()))
if w=='cost':m,l=r1();print(sys.argv[2:4],f'{m.ret.mean():+.2%}',P(l))
