"""131巡目: 124〜130巡目の形を、成績で外さずに1つの持ち高へまとめる。決めごとは TICK_RESULTS.md"""
import io,sys,time,contextlib,numpy as np,cells,judge,rb_path
from numba import njit
from multiprocessing import get_context
from score import Box
import ext124,fast125,cal126,prop128,path129,clock130
M=rb_path.M;C=.0086;Z3=np.zeros(3);V=('全部','全部・幅','費用の軽い形','費用の軽い形・幅')
@njit
def band(t,b,h,o):
    p=0.
    for i in range(len(t)):
        if i and b[i]!=b[i-1]: p=0.
        if t[i]==0.: p=0.
        elif abs(t[i]-p)>=h: p=t[i]
        o[i]=p
def part(w,dO,a=0,e=None):
    g=np.zeros(B.nd);k=np.zeros(B.nd);s=slice(a,e);cells.parts(w,dO[s],B.fin[s],B.N[s],B.sc[s],B.b[s],Z3,B.di[s],C,g,k);return g,k
sr=lambda y:y.mean()/y.std()*252**.5
def run(f,det=False):
    X=(G if RAW else Gx)*f;dO=LO*f[B.di];R=np.zeros((4,3,3));q=[]
    for h in range(3):
        u=[x for x in range(3) if x!=h];z=sum(X[:,D[i]].mean(1)/X[:,D[i]].std(1) for i in u);tr=np.concatenate([D[i] for i in u]);c=(np.sign(z)/X[:,tr].std(1)).astype('f4')
        for m in(0,1):
            j=np.ones(len(c),bool) if m==0 else CH;e=(c[j]@E[j][:,a0[h]:a1[h]] if m else c@E[:,a0[h]:a1[h]]).astype(float);N=B.N[a0[h]:a1[h]];iN=np.where(N>0,1/np.where(N>0,N,1),0.)
            for v in(0,1):
                t=e
                if v: t=np.zeros(len(e));band(e,B.b[a0[h]:a1[h]],.25*np.abs(e).mean(),t)
                g,k=part(t*iN,dO,a0[h],a1[h]);d=D[h];y=g[d]-k[d];yc=(cg*f-ck)[d] if NUL else (cg-ck)[d];R[m*2+v,h]=sr(g[d]),sr(y),sr(y/y.std()*.5+yc/yc.std())-sr(yc)
                if det: q.append((V[m*2+v],h+1,'費用前',round(sr(g[d]),2),'費用後',round(sr(y),2),'上がり幅',round(R[m*2+v,h,2],2),'相関',round(float(np.corrcoef(y,yc)[0,1]),2),'買いの割合',round(float((t>0).mean()/(t!=0).mean()),2)))
    return (R,q) if det else R
NUL=False;RAW=len(sys.argv)>2   # 2つ目の引数: 向きを実際の損益で決める
def world(s):
    global NUL
    NUL=True;return run(np.random.default_rng(131000+s).choice([-1.,1.],B.nd))
B=Box(M+'lex3_tmp.npz');LO=np.load(M+'late.npy').astype(float)
if __name__=='__main__':
    t0=time.time();n=int(sys.argv[1]);assert len(LO)==len(B.x);W=[];nm=[];H=io.StringIO()
    with contextlib.redirect_stdout(H):
        W.append(ext124.rows(B,ext124.sig(ext124.raw()))[2]);S=fast125.forms(B);w=fast125.rows(B,S)[2];ok=[all((x[(B.b==i)]!=0).mean()>.5 for i in range(3)) for x in w];W.append(w[np.array(ok)]);W.append(cal126.rows()[2]);W+=[prop128.rows(B,None)[2],path129.rows(B,None)[2],clock130.pos(B)]
    print('形の数',[len(w) for w in W]);FN=[len(w) for w in W];W=np.concatenate(W);D=[np.flatnonzero(B.wk&(B.db==i)) for i in range(3)];a0=[int(np.flatnonzero(B.b==i)[0]) for i in range(3)];a1=[int(np.flatnonzero(B.b==i)[-1])+1 for i in range(3)]
    P=[part(w,LO) for w in W];G=np.array([p[0] for p in P]);K=np.array([p[1] for p in P]);E=(W*B.N).astype('f4');keep=np.array([all(G[j][d].std()>0 for d in D) for j in range(len(G))]);G,K,E=G[keep],K[keep],E[keep];bar=np.array([(LO[(B.b==i)&(B.N>0)]/B.N[(B.b==i)&(B.N>0)]).mean() for i in range(3)])
    Gx=np.array([G[j]-np.bincount(B.di,E[j]*bar[B.b],minlength=B.nd) for j in range(len(G))]);print('上げ下げを引いた形の年率シャープ 最小と最大',*[f(np.array([Gx[:,d].mean(1)/Gx[:,d].std(1)*252**.5 for d in D])).round(2) for f in(np.min,np.max)]);cs=np.array([np.mean([K[j][d].mean()/G[j][d].std()*252**.5 for d in D]) for j in range(len(G))]);CH=cs<=.3;print('使う形',len(G),'費用の軽い形',CH.sum())
    np.savez(M+'forms131.npz',Gx=Gx[:,B.wk],db=B.db[B.wk],fam=np.repeat(np.arange(6),FN)[keep])
    w2=judge.cand2(B);cg,ck=part(w2,B.dO);print('候補2(約定の遅れなし)',[round(sr((cg-ck)[d]),2) for d in D]);cg,ck=part(w2,LO);print('候補2(5分遅れ)',[round(sr((cg-ck)[d]),2) for d in D])
    R,q=run(np.ones(B.nd),True);print(*[' '.join(map(str,x)) for x in q],sep='\n');t1=time.time();run(np.ones(B.nd));print('1回',round(time.time()-t1,2),'秒',flush=True)
    if n:
        with get_context('fork').Pool(4) as p: U=np.array(p.map(world,range(n),chunksize=10))
        np.savez(M+'net131.npz',R=R,U=U)
        for c,t in((0,'費用前'),(1,'費用後'),(2,'上がり幅')):
            a=R[:,:,c].mean(1);u=U[:,:,:,c].mean(2);mx=((u-u.mean(0))/u.std(0)).max(1);print(t,dict(zip(V,a.round(2))),'95%点',np.percentile(u,95,0).round(2),'位置%',(u<a).mean(0).round(3)*100,'最高の位置%',round(((mx<((a-u.mean(0))/u.std(0)).max()).mean())*100,1))
    print('秒',round(time.time()-t0))
