"""114巡目の逆算: 「上がり幅・上位」が、力ではなく候補2の反対側に立つことから来ていないか。答え合わせには使わない"""
import json,numpy as np,rb_path,cells,judge,lexrun as m
from concurrent.futures import ProcessPoolExecutor
from score import Box
def f(q): return m.one(q,m.B.dO)
if __name__=='__main__':
    M=rb_path.M;B=m.B=cells.B=Box(M+'lex_tmp.npz');L=len(B.x);m.B.Q=np.unpackbits(np.load(M+'lex_select.npz')['Q'],axis=1,count=L).astype(bool);m.NQ=len(B.Q)//2;m.NO=np.zeros(L,bool);m.W_=np.zeros(L);z=np.load(M+'lex_eff.npz');q=z['q'];s=z['s'];mu=B.mu.copy()
    g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(judge.cand2(B),B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,m.C,g,k);yc=((g-k)[B.wk]).astype('f4');yc/=yc.std();db=B.db[B.wk];m.yc=yc;m.D=D=[np.flatnonzero(db==i) for i in range(3)];m.base=[yc[d].mean()/yc[d].std()*252**.5 for d in D]
    for v,nm in((1,'上がり幅・上位'),(0,'単独の点・上位')):
        for p in range(3):
            o=[a for a in range(3) if a!=p];c=s[v][o].min(0);i=np.argpartition(-c,2600)[:2600];i=i[np.argsort(-c[i])]
            R=[]
            for raw in(0,1):
                B.mu=mu*0 if raw else mu
                with ProcessPoolExecutor(4) as P: R.append(list(P.map(f,q[i],chunksize=50)))
            G=np.array([r[0] for r in R[0]],'f4');m.G=G;m.ID=np.arange(2600);kk=m.choose(-np.arange(2600.));y=[np.array([R[w][a][0]-R[w][a][1] for a in kk]) for w in(0,1)];t=y[0]/y[0].std(1)[:,None];t=t.mean(0)
            print(nm,'残した期間',p,'売りの割合',round(float((q[i[kk],1]==1).mean()),2),'候補2との相関',round(float(np.corrcoef(t[D[p]],yc[D[p]])[0,1]),2),'上がり幅 上げ下げの分を引く/引かない',[round(float(m.mixed(w,p)[0]),2) for w in y],'単独',[round(float(m.mixed(w,p)[1]),2) for w in y],flush=True)
    # 力のない反対側: ずっと売りを半分の揺れで足す(費用なし)
    w=np.where(B.N>0,-1/np.where(B.N>0,B.N,1),0.)
    for raw in(0,1): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,mu*(1-raw),B.di,0.,g,k);y=(g[B.wk])[None].astype('f4');print('ずっと売り(費用0)の上がり幅','引かない' if raw else '引く',[round(float(m.mixed(y,p)[0]),2) for p in range(3)])
