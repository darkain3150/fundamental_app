"""227巡目: 探索の点の比べ方。決めごとは TICK_RESULTS.md。使い方: goal227.py 形の数"""
import sys,os;NF=int(sys.argv[1]);H=os.path.dirname(os.path.abspath(__file__));sys.argv=['x'];sys.path[:0]=[H+'/loop_now',H+'/loop']
import numpy as np,now,loop
from concurrent.futures import ProcessPoolExecutor
def job(a):
    sd,n=a;r=np.random.default_rng(22700+sd);P=[];Y=[];Sg=[];tr=0
    while len(P)<n and tr<16*n:
        tr+=1;g=loop.fresh(r,loop.rand(r));y,c=loop.A.run(g)
        if c.min()<10: continue
        z,d=loop.B.run(g)
        if d.min()<10: continue
        q=[]
        for S,v in((loop.A,y),(loop.B,z)): q+=[S.parts(S.resid(v,S.beta(v))).min(),S.parts(v).min()]
        P.append(q);Y.append(np.r_[y[loop.A.wk],z[loop.B.wk]].astype('f4'));Sg.append(g['s'])
    return np.array(P),np.array(Y),np.array(Sg),tr
def acct(R):
    """R: 形×日の損益(%)。到達回数と途中の進み。大きさの決まりは候補3と同じ((E-93)/7、+6%で半分)"""
    E=np.full(len(R),100.);h=np.zeros(len(R))
    for t in range(R.shape[1]): s=np.clip((E-93)/7,0,1);s=np.where(E>106,np.minimum(s,.5),s);E=E+s*R[:,t];k=E>=108;h+=k;E=np.where(k,100.,E)
    return h,(E-100)/8
if __name__=='__main__':
    loop.setup()
    with ProcessPoolExecutor(2) as Q: o=list(Q.map(job,[(i,NF//12) for i in range(12)]))
    P,Y,G=(np.concatenate([x[i] for x in o]) for i in range(3));nA=int(loop.A.wk.sum());V=[Y[:,:nA],Y[:,nA:]];yr=[v.shape[1]/252 for v in V];vt=18/252**.5;print('形',len(P),'試した',sum(x[3] for x in o),'買い',int((G>0).sum()),'年',np.round(yr,2))
    sh=lambda v:v.mean(-1)/(v.std(-1)+1e-12)*252**.5;win={'②':[],'③':[]}
    for a,b in((0,1),(1,0)):
        sd=V[a].std(1)[:,None]+1e-12;tr=V[a]/sd*vt;te=V[b]/sd*vt;h,p=acct(tr);s3=(h+p)/yr[a];H2,_=acct(te);H2=H2/yr[b];S2=sh(te);sc={'①':P[:,2*a],'②':P[:,2*a+1],'③':s3}
        print('選ぶ側','AB'[a],'順位の一致(選ばない側の到達と)',{k:round(float(np.corrcoef(np.argsort(np.argsort(v)),np.argsort(np.argsort(H2+1e-6*S2)))[0,1]),3) for k,v in sc.items()})
        for s,m in(('買い',G>0),('売り',G<0)):
            i=np.flatnonzero(m);print(' ',s,'選ばない: 到達/年',H2[i].mean().round(2),'年率',S2[i].mean().round(2))
            for q in(.01,.05):
                n=max(1,int(len(i)*q));r={}
                for k,v in sc.items():
                    j=i[np.argsort(-v[i],kind='stable')[:n]];w=tr[j].mean(0);z=te[j].mean(0)/w.std()*vt;hb,_=acct(z[None]);r[k]=(H2[j].mean(),S2[j].mean(),hb[0]/yr[b],sh(z))
                for k in win: win[k].append(r[k][0]-r['①'][0])
                print('   上位',q,n,{k:tuple(np.round(x,2).tolist()) for k,x in r.items()})
    print({k:(sum(x>0 for x in v),round(float(np.mean(v)),3)) for k,v in win.items()})
