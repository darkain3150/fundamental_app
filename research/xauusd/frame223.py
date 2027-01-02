"""223巡目: 上の足の向きにそろえる事の上乗せ。入り口は30分足のきっかけを全部。決めごとは TICK_RESULTS.md"""
import sys,os;H=os.path.dirname(os.path.abspath(__file__));sys.argv=['x'];sys.path[:0]=[H+'/loop_now',H+'/loop']
import numpy as np,now,loop
from concurrent.futures import ProcessPoolExecutor
loop.setup();T=[x for x,_ in loop.J['T']];F={x:i for i,(x,_) in enumerate(loop.J['F'])};TR=[i for i,x in enumerate(T) if x.startswith('30分 ')]
NM=[x[3:-1] for x in F if x.startswith('1日 ') and x.endswith('↑') and x[:-1]+'↓' in F];EX=([-1,46,1.5,0,0,0,0],[-1,230,1.5,0,0,0,0])
ARM=dict(なし=[],足2時間=['2時間'],足4時間=['4時間'],日足=['1日'],日足と4時間=['1日','4時間'],日足と逆=['-1日'])
def job(a):
    S=(loop.A,loop.B)[a[0]];s=a[1];out={};r=np.random.default_rng(223);day=S.day-S.day[0];L=len(S.day);sh=[int(x) for x in r.integers(46*20,L-46*20,4)]
    for k,v in ARM.items():
        for real in ((1,) if k=='なし' else (1,0)):
            y=np.zeros(S.nd);n=0;hit=[]
            for nm in (NM if v else NM[:1]):
                M=np.ones(L,bool)
                for f in v: up=(s>0)!=f.startswith('-');M&=S.F[F[f.strip('-')+' '+nm+('↑' if up else '↓')]]
                hit.append(M.mean())
                for M2 in ([M] if real else [np.roll(M,x) for x in sh]):
                    for t in TR:
                        q=S.TI[2*t+(s<0)];q=q[M2[q]]
                        for e in EX:
                            if len(q): z,c=S.run(dict(t=2*t+(s<0),t2=0,k2=0,c=[],s=s,e=e),ix=q);y+=z;n+=int(c.sum())
            out[k,real]=(y[S.wk],n,float(np.mean(hit)))
    return a,out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as Q: R=dict(Q.map(job,[(i,s) for i in(0,1) for s in(1,-1)]))
    print('向きの決め方',len(NM),'きっかけ',len(TR),NM);r=np.random.default_rng(1);ix={}
    for i,S in((0,loop.A),(1,loop.B)): D=int(S.wk.sum());ix[i]=np.array([(r.integers(0,D-20,D//21+1)[:,None]+np.arange(21)).ravel()[:D] for _ in range(1000)])
    for k in ARM:
        tot=np.zeros(1000);pt=0
        for s in(1,-1):
            o=[]
            for i in(0,1):
                y,n,h=R[i,s][k,1];c=y.sum()/n*100;a=f'後{c:.2f} 前{c+1.72:.2f} 成立{h:.2f}'
                if k!='なし': z,m,_=R[i,s][k,0];d=c-z.sum()/m*100;b=(y[ix[i]].sum(1)/n-z[ix[i]].sum(1)/m)*100;tot+=b/4;pt+=d/4;a+=f' 差{d:+.2f}({np.percentile(b,5):+.2f}〜{np.percentile(b,95):+.2f})'
                o.append(a)
            print(k,'買い' if s>0 else '売り',' | '.join(o))
        if k!='なし': print('   4つの平均の差',round(pt,2),np.percentile(tot,[5,95]).round(2))
