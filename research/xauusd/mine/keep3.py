"""123巡目: 決済62通りの順番が期間をまたいで残るか。決めごとは TICK_RESULTS.md"""
import json,time,numpy as np,rb_path,cells,lexrun as m
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from score import Box
M=rb_path.M;C=.0086
def job(k):
    W=np.zeros((2,NE,len(B.x)),'f4');w=np.zeros(len(B.x));NO=np.zeros(len(B.x),bool)
    for t in KT[k::16]:
        for s in(0,1):
            for e in range(NE):
                if e<NQ: qt=Q[2*e+s];P=(230,0.,0.,0.,0.)
                else: P=tuple(map(float,m.PX[e-NQ][1:6]));qt=NO
                m.walk2(B.T[t],qt,1.-2*s,*P,B.x,B.N,B.st,B.b,w);W[s,e]+=w
    return W
def world(j,cost=False):
    f=np.ones(Gs.shape[2]) if j<0 else np.random.default_rng(123000+j).choice([-1.,1.],Gs.shape[2]);r=[]
    for s in(0,1):
        Y=Gs[s]*f-(Ks[s] if cost else 0);z=[Y[:,d].mean(1)/Y[:,d].std(1) for d in D];z=[(y-y.mean())/y.std() for y in z];r.append(np.mean([(z[a]*z[c]).mean() for a,c in((0,1),(0,2),(1,2))]))
    return r
if __name__=='__main__':
    t0=time.time();B=Box(M+'lex3_tmp.npz');KT=np.load(M+'lex_eff.npz')['KT'];J=json.load(open(rb_path.HERE+'/lex_parts.json'));Q=np.unpackbits(np.load(M+'lex_select.npz')['Q'],axis=1,count=len(B.x)).astype(bool);NQ=len(Q)//2;NE=NQ+len(m.PX);NM=J['Q']+[x[0] for x in m.PX]
    with ProcessPoolExecutor(4,mp_context=get_context('fork')) as P: W=sum(P.map(job,range(16)))/len(KT)
    z3=np.zeros(3);G=np.zeros((2,NE,B.nd));K=np.zeros((2,NE,B.nd))
    for s in(0,1):
        for e in range(NE): cells.parts(W[s,e].astype('f8'),B.dO,B.fin,B.N,B.sc,B.b,B.mu,B.di,C,G[s,e],K[s,e])
    Gs,Ks=G[:,:,B.wk],K[:,:,B.wk];db=B.db[B.wk];D=[np.flatnonzero(db==i) for i in range(3)];a=np.array(world(-1))
    with get_context('fork').Pool(4) as P: U=np.array(P.map(world,range(1000),chunksize=25))
    for s in(0,1): print(('買い','売り')[s],'一致(費用の前)',a[s].round(3),'無作為 中央',np.median(U[:,s]).round(3),'95%点',np.percentile(U[:,s],95).round(3),'位置%',round((U[:,s]<a[s]).mean()*100,1),'費用の後',round(world(-1,True)[s],3))
    z=(U-U.mean(0))/U.std(0);v=(a-U.mean(0))/U.std(0);print('最高どうしの位置%',round((z.max(1)<v.max()).mean()*100,1),'秒',round(time.time()-t0))
    S=np.array([[Gs[s][:,d].mean(1)/Gs[s][:,d].std(1)*252**.5 for d in D] for s in(0,1)])
    for s in(0,1): o=np.argsort(-S[s].min(0));print(('買い','売り')[s],'上',[(NM[i],S[s][:,i].round(2).tolist()) for i in o[:4]],'下',[(NM[i],S[s][:,i].round(2).tolist()) for i in o[-3:]])
