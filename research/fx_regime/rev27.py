"""The one survivor (a month-long stretch unwinds) on 27 years, alone and with permissions from outside data; then what an account with the real lines can expect."""
from lf27 import *
D_=z0(dy(yy,20)).fillna(0);R={f'stretch {k}d unwinds':-m(k) for k in(10,20,40)}
R['20d, widest gaps only']=(-m(20)).where(z0(m(20)).abs()>1.2,0)
R['20d, yields disagree with the move']=(-m(20)).where(np.sign(z0(m(20)))!=np.sign(D_),0)
R['20d, VIX calm']=(-m(20)).mul(calm*1.,axis=0);R['20d, VIX high']=(-m(20)).mul((~calm)*1.,axis=0)
R['20d, not against carry']=(-m(20)).where(np.sign(z0(-m(20)))==np.sign(z0(R3)),0)
R['20d, funds crowded the same way']=(-m(20)).where(np.sign(z0(m(20)))==np.sign(pct(cl).fillna(0)),0)
R['20d + carry']=z(-m(20))+z(R3);R['20d + carry + yield gap']=z(-m(20))+z(R3)+z(-resid(20)).fillna(0)
Q={n:pnl(book(s)) for n,s in R.items()}
for n,(p,g) in Q.items():print(f'{n:36s} net',[f'{sh(p[a:b]):+.2f}' for a,b in P],'before cost',[f'{sh(g[a:b]):+.2f}' for a,b in P],'years net>0 %d/28'%(p.groupby(p.index.year).sum()>0).sum())
rng=np.random.default_rng(0)
def account(p,risk,lock,a,b):
    "month restarts at 0; day -3.5% closes the day, month floor -7%, everything closed at lock; daily marks"
    x=(p[a:b]/p[:'2023-12-31'].std()*risk);o=[];w=0
    for _,v in x.groupby(x.index.to_period('M')):
        e=0
        for d in v:
            w=min(w,d);e+=max(d,-3.5);e=min(e,lock)
            if e>=lock or e<=-.07*100:break
        o.append(e)
    o=np.array(o);return o,w
best=max(Q,key=lambda n:sh(Q[n][0][:'2023-12-31']));print('chosen on <=2023:',best)
al=pd.DataFrame({n:q[0] for n,q in Q.items()}).join(pd.read_pickle('/tmp/claude-0/s/676557179081/scratchpad/lf27.pkl'));bb=al[:'2023-12-31'].mean()/al[:'2023-12-31'].std();nm=bb.idxmax();print('best of all',len(al.columns),'views on <=2023:',nm,round(bb.max()*252**.5,2),'then 2024-26:',round(sh(al[nm]['2024':]),2))
for n in dict.fromkeys((best,nm)):
    for risk in(.3,.6,1.):
        for a,b in(('1999-06','2023-12'),('2024-01','2026-09')):
            o,w=account(al[n],risk,2.2,a,b);print(f'{n:32s} daily sd {risk}% {a}..{b}: month mean {o.mean():+.2f}% months>=2% {(o>=2).mean():.0%} worst month {o.min():.1f}% worst day {w:.1f}% nine good months in a row {sum((o[i:i+9]>=2).all() for i in range(len(o)-8))}/{len(o)-8}')
