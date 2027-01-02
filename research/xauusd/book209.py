"""209巡目: 直近(A・B)で費用後が両側プラスの11形を等しい揺れで束ねる。2026年は読まない。決めごとは TICK_RESULTS.md。使い方: book209.py"""
import sys,os;sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/mine',H+'/loop',H]
import numpy as np,pandas as pd
def job(a):
    import recent as r;m=r.patch();import case188 as k8
    n,S=a
    if n[0]=='案': k=int(n[1:]);return n,S,[(f,k8.go(B,k8.sig(B,k,f))) for f in k8.CASES[k] for B in[k8.load(S,f)]]
    if n[0]=='形':
        import jun185 as J;y,p,_=J.book(J.Part(S,int(n[1:])));return n,S,[(0,(y,p))]
    B=k8.load(S,15)
    if n=='191ホ': import flow191 as M;p=M.prep(B);g,P=M.spots(p);R=M.rec(B,p,g*(M.split(p,g)==1),P)
    if n=='192ヘ': import week192 as M;R=M.rec(B,M.prep(B),M.C0,True)
    if n=='194広': import wide194 as M;R=M.rec(B)[0]['広']
    if n=='195失': import brk195 as M;R=M.rec(B)[0]['失']
    if n=='196上': import drv196 as M;R=M.REC['196'](B)[0]['上'] if '196' in M.REC else M.REC[196](B)[0]['上']
    return n,S,[(15,k8.go(B,R))]
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import recent as r
    NM=['案2','案5','案12','案13','191ホ','192ヘ','194広','195失','196上','形60','形15'];G={S:r.G(S+'.npz') for S in'AB'};Y={}
    with ProcessPoolExecutor(3) as Q: Z=list(Q.map(job,[(n,S) for n in NM for S in'AB']))
    for n,S,v in Z: Y[n,S]={f:x[0] for f,x in v};C=[len(x[1]) for f,x in v];Y[n,S,'回']=C
    for n in NM: print(n,{f:[round(float(G[S].whole(Y[n,S][f])),2) for S in'AB'] for f in Y[n,'A']},'回数',Y[n,'A','回'],Y[n,'B','回'])
    sd=lambda y,S:y[G[S].wk].std();O=dict(A='B',B='A');U={S:{n:sum(y/sd(Y[n,O[S]][f],O[S]) for f,y in Y[n,S].items())/len(Y[n,S]) for n in NM} for S in'AB'}
    for S in'AB':
        g=G[S];c=g.c/sd(G[O[S]].c,O[S]);T={'①束11':sum(U[S].values()),'②案2なし':sum(v for n,v in U[S].items() if n!='案2'),'③候補2+案2/2':c+.5*U[S]['案2'],'④案2':U[S]['案2'],'候補2':c}
        dt=pd.to_datetime(g.ud,unit='D');k=g.wk
        for t,y in T.items():
            m=pd.Series(y).groupby(dt.to_period('M')).sum()/y[k].std()/21**.5;b=z=0
            for x in m: b=b+1 if x<0 else 0;z=max(z,b)
            print(S,t,'年率',round(float(g.whole(y)),2),'マイナス月',int((m<0).sum()),'/',len(m),'最長',z,'相関 候補2',round(np.corrcoef(y[k],c[k])[0,1],2),'買い持ち',round(np.corrcoef(y[k],g.h[k])[0,1],2))
