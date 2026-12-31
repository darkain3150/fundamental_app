"""⑧入る時点で分かる一致 ③早い撤退 ④建値で守る ⑤口座で守る"""
import sys
from def_a import *
P3=['C1','C3','C4']
def score(g,col='R'):
    v=g.sort_values('x')[col];c=v.cumsum();dd=(c.cummax().clip(lower=0)-c).max();mo=g[col].groupby(pd.DatetimeIndex(g.xt).to_period('M')).sum()
    return dict(n=len(g),R=v.mean(),neg=v[v<0].sum(),dd=dd,ratio=v.sum()/dd if dd>0 else np.nan,nm=(mo<0).sum(),wm=mo.min())
def f(s): return f"n{s['n']} 平均{s['R']:+.3f} 負け合計{s['neg']:.0f} 下落{s['dd']:.1f} 利益/下落{s['ratio']:+.2f} マイナス月{s['nm']} 最悪月{s['wm']:+.1f}"
def prior(p):
    a=np.zeros(len(p),int);b=np.zeros(len(p),int);p=p.sort_values('ei')
    for _,ix in p.groupby('day').indices.items():
        for u,i in enumerate(ix):
            for j in ix[:u]:
                if p.ei.values[j]<p.ei.values[i]: 
                    if p.d.values[j]==p.d.values[i]: a[i]+=1
                    else: b[i]+=1
    return p.assign(same=a,opp=b)
@njit(cache=True)
def alt(o,h,l,ei,d,sl,xi,T,xr,be,half,k):
    n=len(ei);R=np.zeros(n);X=np.zeros(n,np.int64)
    for i in range(n):
        e=o[ei[i]]+(.35 if d[i]>0 else -.05);D=sl[i];st=e-d[i]*D*k;got=0.;w=1.;on=False;j=ei[i]
        while True:
            cl=o[j]+(-.05 if d[i]>0 else .35)
            if j>=xi[i] or j>=len(o)-1: x=cl;break
            if T>0 and j==ei[i]+T and d[i]*(cl-e)<=xr*D: x=cl;break
            if d[i]>0 and l[j]<=st: x=min(o[j],st)-.05;break
            if d[i]<0 and h[j]+.3>=st: x=max(o[j]+.3,st)+.05;break
            if be>0 and not on and (h[j]-e if d[i]>0 else e-l[j]-.3)>=be*D:
                on=True;st=e+d[i]*.05
                if half: got=.5*be;w=.5
            j+=1
        R[i]=got+w*d[i]*(x-e)/D;X[i]=j
    return R,X
if __name__=='__main__':
    p=prior(q[q.s.isin(P3)])
    if sys.argv[1]=='8':
        print('⑧入る時点で既に出ていた別シグナル(先読みなし)');tt=lambda x:x.mean()/x.std()*len(x)**.5 if len(x)>2 else np.nan
        for s in P3+['全体']:
            g=p if s=='全体' else p[p.s==s]
            for n,k in(('なし',(g.same==0)&(g.opp==0)),('同じ向きだけ',(g.same>0)&(g.opp==0)),('  うち2本',(g.same>1)&(g.opp==0)),('逆向きあり',g.opp>0)):
                z=g[k];print(f' {s} {n:7s} n{len(z)} {z.R.mean():+.3f}(t{tt(z.R):+.1f}) 負け率{(z.R<=0).mean()*100:.0f}% 年別 '+' '.join(f'{y}:{z.R[z.y==y].mean():+.3f}(n{(z.y==y).sum()})' for y in(2023,2024,2025)))
        for n,m in(('設計',p.y<2025),('2025',p.y==2025)):
            g=p[m];print(n,'全部    ',f(score(g)));r=np.random.default_rng(0)
            for w,k in(('同じ向きの先行ありだけ',(g.same>0)&(g.opp==0)),('逆向きの先行を除く',g.opp==0)):
                h=g[k];R=np.array([score(g.iloc[np.sort(r.choice(len(g),len(h),replace=False))])['ratio'] for _ in range(300)]);print(n,w,f(score(h)),f'| 無作為95%点{np.percentile(R,95):.2f}')
    else:
        G=[('元',0,0,0,False,1.)]+[(f'③{T}分後に{x}R以下で撤退',T,x,0,False,1.) for T in(30,60,120,240) for x in(0,-.1,-.2)]+[(f'③損切り{k}倍',0,0,0,False,k) for k in(.5,.7)]+[(f'④{b}Rで建値{"+半分利確" if h else ""}',0,0,b,h,1.) for h in(False,True) for b in(.3,.5,.75)]
        xi=pd.concat([e[e.s==s].drop_duplicates('ei').set_index('ei').xi.rename(s) for s in P3],axis=1);p['xi']=[xi.at[i,s] for i,s in zip(p.ei,p.s)];B={}
        for n,T,x,b,h,k in G:
            R,X=alt(A.o,A.h,A.l,p.ei.values,p.d.values.astype(float),p.sl.values,p.xi.values.astype(np.int64),T,x,b,h,k);g=p.assign(R=R,x=X,xt=A.t[X]);o=''
            for y,m in(('設計',g.y<2025),('2025',g.y==2025)):
                s=score(g[m]);B.setdefault(y,s);w=s['ratio']>B[y]['ratio'] and s['dd']<B[y]['dd'];o+=f" | {y} {f(s)}{' ◎' if w else ''}"
            if n=='元': assert np.allclose(R,p.R.values,atol=1e-6),abs(R-p.R.values).max()
            print(n,o)
