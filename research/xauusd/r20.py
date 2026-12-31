"""20巡目: 抜けの失敗と、流れのない時期。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r9,r13,r17,r19,r15,port9
from concurrent.futures import ProcessPoolExecutor
M=r9.M;p=M.p.values.astype(float);hi=M.hi.values;lo=M.lo.values;HM=M.hm.values
def rng(n): r=pd.Series(p).rolling(n,min_periods=int(n*.8));return r.max().shift().values,r.min().shift().values
def rules():
    u=np.abs(np.mean([r17.latch(p/1000.,n) for n in r19.NS],0));flat=u<=.2+1e-9
    for n in(96,240):
        h,l=rng(n);w=np.zeros(len(p));c=0;side=0;t0=H=L=ext=0.;o=np.zeros(len(p));st=0
        for i in range(len(p)):
            if not np.isfinite(h[i]): c=side=0;continue
            if c:
                if c*(p[i]-(H+L)/2)>=0 or c*(p[i]-ext)<0: c=0
            if side==0:
                if p[i]>h[i]: side,t0,H,L,ext=1,i,h[i],l[i],hi[i]
                elif p[i]<l[i]: side,t0,H,L,ext=-1,i,h[i],l[i],lo[i]
            else:
                ext=max(ext,hi[i]) if side>0 else min(ext,lo[i])
                if i-t0>8: side=0
                elif L<p[i]<H: c=-side;side=0
            w[i]=c
        yield '抜けの失敗',n,w
        q=r17.latch(p/1000.,n);o=np.zeros(len(p));c=0;t0=0;T=0.
        for i in range(1,len(p)):
            if c and (c*(p[i]-T)>=0 or i-t0>=n//2 or q[i]==c): c=0
            if q[i-1] and q[i]==0: c=-int(q[i-1]);t0=i;T=l[i] if c<0 else h[i]
            elif q[i]: c=0
            o[i]=c
        yield '真ん中まで戻った抜け',n,o
    h,l=rng(96);z=(p-l)/np.where(h>l,h-l,np.nan);w=np.zeros(len(p));c=0
    for i in range(len(p)):
        if not np.isfinite(z[i]) or not flat[i]: c=0
        else:
            if c*(z[i]-.5)>=0: c=0
            if z[i]<.25: c=1
            elif z[i]>.75: c=-1
        w[i]=c
    yield '流れのない時の端',96,w
    op=pd.Series(np.where(HM==1830,p,np.nan)).groupby(M.day.values).transform('max').values;R=2*r9.RG;w=np.zeros(len(p));c=0;D=M.day.values
    for i in range(1,len(p)):
        if D[i]!=D[i-1] or HM[i]>=1630 and HM[i]<1830: c=0
        elif c==0 and flat[i] and np.isfinite(op[i]) and R[i]>0 and HM[i]!=1830 and abs(p[i]-op[i])>.8*R[i]: c=-np.sign(p[i]-op[i])
        w[i]=c
    yield '1日の行き過ぎ','8割',w
if __name__=='__main__':
    sh=port9.sh;SG=port9.SEG;print('平均日幅の半分の中央(1000分の1$)',np.nanmedian(r9.RG))
    base=[w for k,n,w in r19.rules() if n=='ドルと円'][0];b=r15.day(r13.pnl(base)[0]);sd=lambda y:pd.concat([y[q:s] for q,s in(SG['選1'],SG['選2'])]).std();f=lambda y:{s:round(float(sh(y[q:v])),2) for s,(q,v) in SG.items()};print('元の形',f(b))
    with ProcessPoolExecutor(4) as P:
        for (_,_,w),(k,n,r,_,_,_,g,pc) in zip(rules(),P.map(r15.one,rules())): y=r15.day(r);print(k,n,'回数',round(r13.pnl(w)[2]/2),{s:round(float(v),2) for s,v in g.items()},'順位',round(pc*100),'元の形との組',f(b/sd(b)+y/sd(y)),'★選' if g['選1']>0 and g['選2']>0 and pc>=.95 else '',flush=True)
