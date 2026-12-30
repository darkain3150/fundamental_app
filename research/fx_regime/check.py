import sys;from port import *
import eng
w=sys.argv[1];BEST=('unwind',1.8,'none','dip','more');J=np.array([('JPY' not in p) for p in PAIRS])
if w=='best':
    M,F,E,X=ctx();s=sig(M,F,E,X,*BEST);cf=MG['tight']
    def show(nm,M,s,cf,**k):m,l=run(M,[s],[cf],**k);p,wn,c=st(M,l);print(f'{nm:34s} mean {m.ret.mean():+.2%} months',np.round(100*m.ret.to_numpy(),1),f'>=4%: {(m.ret>=.04).sum()} pips {p:+.1f} n/mo {c:.1f} win {wn:.1f}% | worst day {m.wd.min():.2%} min eq {m.min_eq.min():.3f} risk {m.risk.max():.2%}');return m,l
    m,l=show('base',M,s,cf);q,_=show('no monthly reset',M,s,cf,reset=False)
    show('without JPY pairs',M,s,cf,only=J);show('JPY pairs only',M,s,cf,only=~J);show('EUR/GBP/USD/CHF.. trade same, size x2',M,s,cf,k=.1,rmax=.021);show('flat size',M,(s[0],s[1],np.ones_like(s[2])),cf);show('smaller when gap larger',M,sig(M,F,E,X,*BEST[:4],'less'),cf)
    c1=list(cf);c1[3]=1;c1[8]=1.;show('no pyramiding',M,s,c1);c1=list(cf);c1[4],c1[5]=1.,.5;show('partial take-profit added',M,s,c1)
    for a,b in((1.5,.04),(1.,0.)):M2,F2,E2,X2=ctx(a,b);show(f'spread x{a}, swap {b:.0%}/y',M2,sig(M2,F2,E2,X2,*BEST),cf)
    p=(l[:,2]%28).astype(int);f=np.array([1. if j<0 else 1/1 for j in M.jc]);R_=l[:,4]/l[:,6];wk=(M.t[l[:,0].astype(int)].normalize()-pd.to_timedelta(M.t[l[:,0].astype(int)].dayofweek,unit='D')).strftime('%m-%d')
    g=pd.Series(R_).groupby(np.asarray(wk)).sum().sort_values(ascending=False);print('R total',g.sum().round(1),'weeks',len(g),'positive',(g>0).sum(),'top3',g.head(3).round(1).to_dict());print('R by pair',pd.Series(R_).groupby(np.array(PAIRS)[p]).agg(['sum','size']).round(1).sort_values('sum',ascending=False).T.to_string())
if w=='null':       # shift signals against prices by whole weeks: same signal statistics, no information
    part=int(sys.argv[2]);M,F,E,X=ctx();wkb=np.searchsorted(M.HT,pd.date_range('2026-01-05',periods=39,freq='7D'));out=[]
    SG=[(sig(M,F,E,X,'unwind',t,q,ti,'more'),MG[g]) for t in(1.2,1.8,2.4) for q in('none','range') for ti in('none','dip','break') for g in('single','tight','pyr')]
    for sh in range(part,38,4):
        k=0 if sh==0 else 120*sh;mm=[]
        for (d,a,z),c in SG:m,l=run(M,[tuple(np.roll(x,k,0) for x in (d,a,z))],[c]);mm.append(m.ret.mean())
        out.append((sh,np.mean(mm),np.max(mm),np.mean(np.array(mm)>0)))
    pd.DataFrame(out).to_pickle(f'{S}/null{part}.pkl')
if w=='sum':
    d=pd.concat([pd.read_pickle(f'{S}/null{i}.pkl') for i in range(4)]);r=d[d[0]==0].iloc[0];n=d[d[0]!=0];n=n[(n[0]>4)&(n[0]<35)];print('real avg/max/share+',r[1:].round(4).tolist(),'| shifted: avg',n[1].mean().round(4),'share with avg>=real',(n[1]>=r[1]).mean().round(3),'max>=real',(n[2]>=r[2]).mean().round(3),'median max',n[2].median().round(4),'N',len(n))
if w=='causal':
    M,F,E,X=ctx();z=np.load(S+'/fx/panel.npz');t=pd.DatetimeIndex(z['t']);a=np.asarray((t>='2026-01-01')&(t<'2026-06-10 10:20'));P={x:z[x][a] for x in('t','o','h','l','c','real')};m=data.Mkt(None,panel=P);f,e=build(m);n=len(m.HT)-1;bad=[k for d,D in((f,F),(e,E)) for k in d if not np.allclose(d[k][:n],D[k][:n],equal_nan=True,atol=1e-6)];print('causality mismatches',bad)
    s=sig(M,F,E,X,'unwind',1.8,'none','dip','flat');C_=np.array([MG['tight']],float);r=[]
    for en in(engz.sim,eng.sim):
        g=(s[2][None],) if en is engz.sim else ();r.append(en(M.o,M.h,M.l,M.c,M.hb,M.day.astype(np.int64),M.day.astype(np.int64),M.nite.astype(np.int64),M.fri,M.bad,M.sp,M.sl,M.sw[2026],M.jc,s[0][None].astype(float),s[1][None],*g,M.AT,C_,0,M.b[3],1e7,1e7,.05,.0105,.021,.021,.035,.93,1.15,M.b1,M.b2,M.real,np.zeros((9000,8)),np.zeros(len(M.t)))[0])
    print('engine equal to tested engine:',r[0]==r[1])
