"""45巡目: ③の追う損切りの幅をならし、無作為に早く閉じた場合と比べる。決めごとは TICK_RESULTS.md"""
import numpy as np,r15,r25
from r44 import *
WD=(.75,1.,1.5,2.);st=s_;en=np.append(s_[1:],len(C))
def tr(w): return sim2(W,l_,O,H,L,C,ST,NN,200.,0.,w,NO)
def ens():
    X=[tr(w) for w in WD];return [np.mean([x[i] for x in X],0) for i in range(3)]+[X[0][3],[x[4] for x in X]]
def cuts(w):
    """閉じた回の (区間, 建ててからの本数)"""
    o=tr(w)[2];base_=tr(0.)[2];q=np.where((o==0)&(base_!=0))[0];a=[]
    for g in np.unique(l_[q]): i=q[l_[q]==g];a.append((g,i[0]-st[g]))
    return a
CT=[cuts(w) for w in WD];LIVE=np.unique(l_[tr(0.)[2]!=0])
def rnd(seed):
    g=np.random.default_rng(seed);R=0
    for a in CT:
        w=W.copy()
        for kind in(True,False):
            e=[x for x in a if nt_[x[0]]==kind];pool=LIVE[nt_[LIVE]==kind]
            for (_,n_),z in zip(e,g.choice(pool,len(e),replace=False)): w[min(st[z]+n_+1,en[z]):en[z]]=0
        R=R+sim(w,O,H,L,C,ST,NN,200.)[0]/len(CT)
    y=r25.day(R);return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3=go('なし');g0=f(r25.day(r3[0]));t0=f(r15.day(n(R0)+n(grid(r3[0],r3[1])[0])));r,b,o,c,cx=ens();g=f(r25.day(r));t=f(r15.day(n(R0)+n(grid(r,b)[0])))
    with ProcessPoolExecutor(4) as P: X=np.array(list(P.map(rnd,range(200),chunksize=5)))
    y=r25.day(r);p=(X[:,0]<sh(cut(y))).mean();assert [len(a) for a in CT]==cx,([len(a) for a in CT],cx)
    ok=all(g[z]>g0[z] for z in('選1','選2','全')) and t['全']>t0['全'] and sum(t[z]>t0[z] for z in('確1','確2','最後'))>=2 and p>=.95
    print('③',g0,'\n今の組',t0,'\nならした形 閉じた',cx,g,'\n   組',t,'\n無作為 選ぶの順位',round(p*100,1),'全',round((X[:,1]<sh(y)).mean()*100,1),'無作為の中央',np.median(X,0).round(2),'★' if ok else '');print('終了')
