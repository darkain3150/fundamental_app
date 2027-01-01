"""118巡目: 候補2を、広げた場面で半分に減らす。決めごとは TICK_RESULTS.md"""
import json,time,numpy as np,rb_path,cells,judge
from concurrent.futures import ProcessPoolExecutor
from score import Box
M=rb_path.M;C=.0086;Z=np.zeros(3);HF=.5
def ev(w,dO): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,dO,B.fin,B.N,B.sc,B.b,Z,B.di,C,g,k);return (g-k)[B.wk]
def sh(y): return np.array([y[d].mean()/y[d].std()*252**.5 for d in D])
def mult(F,q): f,o,s=q;c=F[f]!=o;return np.where(c&(S0 if s==2 else SP if s==0 else SN),HF,1.)
def run(F,late=False):
    u=np.array([sh(ev(W*mult(F,q),B.dO))-base for q in Q]);r=np.zeros((2,3));c=[]
    for p in range(3):
        o=[a for a in range(3) if a!=p];k=np.argsort(-u[:,o].min(1));m=np.mean([mult(F,Q[i]) for i in k[:20]],0);r[0,p]=u[k[0],p];r[1,p]=sh(ev(W*m,B.dO))[p]-base[p];c.append((k[:20],m))
    return r,c,u
def world(j):
    r=np.random.default_rng(118000+j);F=np.empty_like(FF)
    for i in range(3): a=np.flatnonzero(B.b==i);n=len(a);F[:,a]=np.roll(FF[:,a],r.integers(920,n-920),1)
    return run(F)[0].mean(1)
if __name__=='__main__':
    t0=time.time();B=Box(M+'lex_tmp.npz');KF=np.load(M+'lex_eff.npz')['KF'];FF=B.F[KF];W=judge.cand2(B);SP=W>0;SN=W<0;S0=W!=0;db=B.db[B.wk];D=[np.flatnonzero(db==i) for i in range(3)];base=sh(ev(W,B.dO));Q=[(f,o,s) for f in range(len(KF)) for o in(False,True) for s in(0,1,2)];r,c,u=run(FF);LO=np.load(M+'late.npy');lb=sh(ev(W,LO));late=[np.mean([sh(ev(W*mult(FF,Q[c[p][0][0]]),LO))[p]-lb[p] for p in range(3)]),np.mean([sh(ev(W*c[p][1],LO))[p]-lb[p] for p in range(3)])]
    assert abs(base-np.array([1.07,1.40,1.56])).max()<.006,base                      # 109巡目以降の同じ費用の値と一致
    print('候補2',base.round(2),'全1386の平均',u.mean(0).round(3),'最高(3期間の低い方)',u.min(1).max().round(3));J=json.load(open(rb_path.HERE+'/lex_parts.json'))['F']
    for p in range(3): print('残した期間',p,[(J[KF[Q[i][0]]][0],('中で','外で')[Q[i][1]],('買い','売り','両方')[Q[i][2]],u[i].round(2).tolist()) for i in c[p][0][:3]])
    with ProcessPoolExecutor(3) as P: U=np.array(list(P.map(world,range(400),chunksize=4)))
    v=r.mean(1);j=int(v.argmax());p=(U.max(1)<v[j]).mean()*100;print('1つ',r[0].round(2),v[0].round(3),'上位20の平均',r[1].round(2),v[1].round(3),'5分遅れ',np.round(late,3),'位置%',round(p,1),'中央',np.median(U.max(1)).round(3),'95%点',np.percentile(U.max(1),95).round(3),'★線を越えた' if p>=95 and v[j]>=.2 and r[j].min()>0 and late[j]>=.2 else '線に届かない','秒',round(time.time()-t0))
