"""215巡目: 案の書いたとおりの形を測る(ループの登りは使わない)。決めごとは TICK_RESULTS.md。使い方: idea215.py I088。先に mix214.py を動かす(a214.npz)"""
import sys,os,json;ID=sys.argv[1];H=os.path.dirname(os.path.abspath(__file__));sys.argv=['now.py','x'];sys.path[:0]=[H+'/loop_now',H+'/loop']
import numpy as np
W=os.environ['XAU_WORK'].rstrip('/')+'/'
import engine,now,loop;loop.setup()
g=loop.ideas()[ID][0];ND=[dict(x,c=[]) for x in g];Z=np.load(W+'a214.npz');yr=lambda y:y.mean()/y.std()*252**.5
def go(S,G): R=[S.run(x) for x in G];return [r[0] for r in R],[int(r[1].sum()) for r in R]
S2={n:engine.Side(W+'loop_now/'+n+'.npz') for n in'AB'};Y={n:(go(S2[n],g),go(S2[n],ND)) for n in S2};O=dict(A='B',B='A')
mk=lambda n,i:sum(y/Y[O[n]][i][0][j][S2[O[n]].wk].std() for j,y in enumerate(Y[n][i][0]))/len(g)
for n,S in S2.items():
    y,e=mk(n,0),mk(n,1);u=S.ud[S.wk] if hasattr(S,'ud') else np.unique(S.day)[S.wk];a=y[S.wk];b=e[S.wk];i=np.searchsorted(Z[n+'_ud'],u);assert (Z[n+'_ud'][i]==u).all();c,p=Z[n+'_c'][i],Z[n+'_y'][i];c3=c+.5*p;sd=c3.std();t=c3/sd+.5*a/a.std();X=t/t.std()-c3/sd
    print(n,'形ごと',[round(yr(v[S.wk]),2) for v in Y[n][0][0]],'回数',Y[n][0][1],'| 束',round(yr(a),2),'÷誤差',round(yr(a)*(len(a)/252)**.5,2),'場面なし',round(yr(b),2),Y[n][1][1],'| 相関 候補2',round(np.corrcoef(a,c)[0,1],2),'候補3',round(np.corrcoef(a,c3)[0,1],2),'| 候補3',round(yr(c3),2),'足すと',round(yr(t),2),'÷誤差',round(X.mean()/X.std()*len(X)**.5,2),flush=True)
for n in'AB':
    S=engine.Side(W+'loop/'+n+'.npz');(y,k),(e,k2)=go(S,g),go(S,ND);f=lambda v:sum(x/x[S.wk].std() for x in v)[S.wk];print('参考(古い側)',n,'束',round(yr(f(y)),2),k,'場面なし',round(yr(f(e)),2),k2,'相関 候補2',round(np.corrcoef(f(y),S.c[S.wk])[0,1],2))
