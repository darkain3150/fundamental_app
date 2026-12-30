import sys;from v3 import *;import itertools
w=sys.argv[1] if w=='' else w
f=ft();u=uw();one=lambda x,c=F_(1.),**k:go3([x],[c],**k)
if w=='nb':
    R=[]
    for wi,dp,la,st_ in itertools.product((.25,.3,.35,.4,.5,.6),(.15,.2,.3,.4,.5),(7,9,11,14),(.35,.5,.75)):
        m,l=one(ft(dips=(dp,),wicks=(wi,),last=la),F_(1.,st_));R.append((wi,dp,la,st_,m.ret.mean(),(m.ret>0).sum(),*m.ret))
    R=pd.DataFrame(R,columns=['wick','dip','last','stop','mean','pos',*range(1,10)]);print('settings',len(R),'positive',(R['mean']>0).mean().round(3),'median',R['mean'].median().round(4),'median months>0',R.pos.median());print({c:R.groupby(c)['mean'].mean().mul(100).round(2).to_dict() for c in('wick','dip','last','stop')});print('avg by month',R[list(range(1,10))].mean().mul(100).round(1).tolist())
if w=='null':
    # same rule, but the wick comes from a wrong day: shift the signal by whole days; plus random sign
    H=len(f[0]);days=[x for x in range(5,175,5)];r=[one(tuple(np.roll(x,24*d+0,0) for x in f))[0].ret.mean() for d in days];rng=np.random.default_rng(1);r2=[]
    for _ in range(40):
        s=rng.choice([-1,1],size=(400,28));di=pd.factorize(M.HT.normalize())[0];r2.append(one((f[0]*s[di],f[1],f[2]))[0].ret.mean())
    print('shifted days: n',len(r),'mean %.4f max %.4f'%(np.mean(r),max(r)),'| random side per pair-day: mean %.4f max %.4f'%(np.mean(r2),max(r2)),'| real %.4f'%one(f)[0].ret.mean())
if w=='ctl':
    show('real',*one(f))
    z=ft(wicks=(-1.,));show('CONTROL bull/bear body, any wick',*one(z));fo=(-f[0],f[1],f[2]);show('CONTROL buy the dip (opposite)',*one(fo));
    for i,c in enumerate(CC):
        k=np.array([c in p for p in PAIRS]);m,l=one(f,only=k);print(c,f'{m.ret.mean():+.2%}',np.round(100*m.ret.to_numpy(),1),'| without',f'{one(f,only=~k)[0].ret.mean():+.2%}')
    m,l=one(f);g=pd.Series(l[:,4]/l[:,6]).groupby(np.asarray(M.t[l[:,0].astype(int)].strftime('%G-%V'))).sum().sort_values(ascending=False);print('weeks',len(g),'pos',(g>0).sum(),'total R',g.sum().round(1),'without top3',g.iloc[3:].sum().round(1),'t',(g.sum()/np.sqrt((g**2).sum())).round(2))
if w=='causal':
    z=np.load(S+'/fx/panel.npz');t=pd.DatetimeIndex(z['t']);import v3
    for cut in('2026-04-15 05:20','2026-08-05 08:20'):
        a=np.asarray((t>='2026-01-01')&(t<cut));mm=data.Mkt(None,panel={x:z[x][a] for x in('t','o','h','l','c','real')});n=len(mm.HT)-1;v3.M=mm;q=ft.__globals__;old=q['M'];q['M']=mm;g=ft();q['M']=old;print(cut,'same signals',np.array_equal(g[0][:n],f[0][:n]),np.allclose(g[2][:n],f[2][:n]))
