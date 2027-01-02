"""210巡目: 人工の優位性を埋めて、探索ループの関門(loop.py の bookline)が見つける割合を測る。決めごとは ../TICK_RESULTS.md。2026年は読まない"""
import sys,os,json;N0=int(sys.argv[1]) if len(sys.argv)>1 else 0;sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../loop_now',H+'/../loop']
import numpy as np,now,loop,engine
W=os.environ['XAU_WORK']+'/loop_now/';nA,nB=(int(np.load(W+s+'.npz',mmap_mode='r') is not None and engine.Side(W+s+'.npz').wk.sum()) for s in'AB');n=nA+nB
L=[json.loads(x) for x in open(W+'ledger.jsonl') if x.endswith('}\n')];raw=np.fromfile(W+'daily.f2','f2');k=min(len(L),len(raw)//n);X=raw[:k*n].reshape(k,n).astype('f4')
I=[i for i in range(k) if not L[i]['flip'] and X[i].std()>0];I=I[:N0] if N0 else I;X=X[I];fam=np.array([L[i]['cfg']['系統'] for i in I]);YR=engine.YR
p,a,pos,line=loop.bookline(X,fam,nA);print('研究',len(I),'日数',nA,nB,'今の値',round(a,2),'位置',round(pos,1),'線',round(line,2),flush=True)
Z=X/X.std(1)[:,None];Z[:,:nA]-=Z[:,:nA].mean(1)[:,None];Z[:,nA:]-=Z[:,nA:].mean(1)[:,None];r=np.random.default_rng(210);Q=400
ir=lambda z:z.mean()/(z.std()+1e-12)*YR;st=lambda z:min(ir(z[:nA]),ir(z[nA:]))
G=r.choice(np.array([-1,1],'f4'),(n,Q));R=.5*(Z[:,:nA]@G[:nA]/nA+Z[:,nA:]@G[nA:]/nB)*YR;U=Z/np.linalg.norm(Z,axis=1)[:,None]
for K in(1,3,6,12):
    S=[r.choice(len(I),K,replace=False) for _ in range(Q)];C=[(U@U[s].T) for s in S]          # 相関
    for q in(0.,.5,.7,1.,1.5,2.):
        if q==0 and K>1: continue
        hit=top=0
        for j in range(Q):
            m=(C[j]*q).max(1) if K>1 else C[j][:,0]*q                                            # いちばん似た仕込みの分だけ
            g=loop.pick(R[:,j]+m,fam);hit+=st(Z[g].sum(0)*G[:,j]+m[g].sum()/YR)>line;top+=len(set(g)&set(S[j].tolist()))/K
        print('K',K,'年率',q,'線を越える%',round(hit/Q*100,1),'上位12に入る%',round(top/Q*100,1),flush=True)
