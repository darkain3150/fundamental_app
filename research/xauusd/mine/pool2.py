"""119巡目: 一覧の決済例のうち、まだ試していない7つ。決めごとは TICK_RESULTS.md。測り方は pool.py と同じ"""
import json,time,numpy as np,rb_path,cells,judge,pool as m
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from score import Box
M=rb_path.M;C=.0086;NM=('スイング追従','利益なしの時間決済','半分確保','段階の損切り','時間で縮む損切り','多数決','環境で切替')
@njit(cache=True)
def walk4(sig,side,md,x,N,st,b,lo,V,er,out):
    """lo: 直前40本の、持つ側から見た安値(side をかけた後)。V: 5つの反対の合図。er: 効率比が高いか"""
    n=len(x);q=False;a=0;e=pk=u=0.;g=False;c=np.zeros(5,np.bool_)
    for i in range(n):
        if i and b[i]!=b[i-1]: q=False
        if q:
            a+=1;v=x[i]*side;pk=max(pk,v);z=a>=230;p=pk-e
            for j in range(5): c[j]|=V[j,i]
            if md==0: z|=v<lo[i]
            elif md==1: z|=e-v>=u or (a>=46 and v<=e)
            elif md==2: z|=e-v>=u or (p>=.5*u and v-e<=.5*p)
            elif md==3: z|=v<=e+(np.floor(p/(.5*u)+1e-9)*.5-1)*u
            elif md==4: z|=v<=e-u*(1-a/230)
            elif md==5: z|=e-v>=u or c.sum()>=3
            elif md==6: z|=(pk-v>=u) if g else (e-v>=u or v-e>=.5*u)
            if z: q=False
        if not q and sig[i] and not st[i] and N[i]>0: u=N[i];e=pk=x[i]*side;a=0;q=True;g=er[i];c[:]=False
        if q: out[i]+=side/u
def roll(v,b,n=40):
    r=np.full(len(v),-np.inf);s=np.lib.stride_tricks.sliding_window_view(v,n).min(1);r[n:]=s[:-1];r[n:][b[n:]!=b[:-n]]=-np.inf;return r
def job(k):
    o=np.zeros((7,len(B.x)))
    for t in KT[k::4]:
        for s in(0,1):
            for d in range(7): walk4(B.T[t],1.-2*s,d,B.x,B.N,B.st,B.b,LO_[s],VT[s],ER,o[d])
    return o
if __name__=='__main__':
    t0=time.time();B=m.B=cells.B=Box(M+'lex3_tmp.npz');L=len(B.x);KT=np.load(M+'lex_eff.npz')['KT'];J=json.load(open(rb_path.HERE+'/lex_parts.json'));Q=np.unpackbits(np.load(M+'lex_select.npz')['Q'],axis=1,count=L).astype(bool)
    W5=[J['Q'].index('4時間 '+a+'(反対)') for a in('CHoCH(構造の転換)','MACDヒストの折り返し','DMIの交差','スーパートレンドの反転','平均20を値段が越える')];VT=[np.array([Q[2*e+s] for e in W5]) for s in(0,1)];LO_=[roll(B.x*(1.-2*s),B.b) for s in(0,1)];ER=B.F[[i for i,f in enumerate(J['F']) if f[0]=='4時間 効率比が高い'][0]].astype(bool)
    # 手で追える点検(値幅1)
    x=np.array([10.,10,10.4,11,11.2,10.55,10.1,8.9]);n=len(x);s=np.zeros(n,bool);s[1]=True;z=np.zeros(n,bool);lo=np.full(n,10.2);V=np.zeros((5,n),bool);V[0,2]=V[1,3]=V[2,4]=True
    for d in range(7): o=np.zeros(n);walk4(s,1.,d,x,np.ones(n),z,np.zeros(n,int),lo,V,z,o);print(NM[d],o)
    with ProcessPoolExecutor(4) as P: W=sum(P.map(job,range(4)))/len(KT)/2
    m.C=C;db=B.db[B.wk];D=m.D=[np.flatnonzero(db==i) for i in range(3)];g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(judge.cand2(B),B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,g,k);yc=(g-k)[B.wk];yc/=yc.std();m.yc=yc;sh=m.sh
    assert abs(np.array([sh(yc[d]) for d in D])-np.array([1.07,1.40,1.56])).max()<.006
    R=[m.parts(w,B.dO) for w in W];G,K,KC=[np.array([r[i] for r in R]) for i in range(3)];a,c,u=m.run(1.,G,K);LA=np.load(M+'late.npy');l=[m.parts(w,LA) for w in W];ul=m.ups(np.array([y[0]-y[1] for y in l]));late=[np.mean([ul[c[p],p] for p in range(3)]),ul.mean()]
    for d in range(7): y=G[d]-K[d];print(NM[d],'売り',round(float((W[d]<0).mean()),2),'相関',round(float(np.corrcoef(y,yc)[0,1]),2),'単独',[round(float(sh(y[q])),2) for q in D],'費用前(上げ下げを引く)',[round(float(sh(G[d][q])),2) for q in D],'費用',[round(float(KC[d][q].mean()/G[d][q].std()*252**.5),2) for q in D],'上がり幅',u[d].round(2))
    r=np.random.default_rng(119);U=np.array([m.run(r.choice([-1.,1.],G.shape[1]),G,K)[0].mean(1) for _ in range(2000)]);v=a.mean(1);j=int(v.argmax());p=(U.max(1)<v[j]).mean()*100
    print('見た後の最良(低い方の期間)',u.min(1).max().round(2),'選んだ形',[NM[q] for q in c],a[0].round(2),v[0].round(3),'平均',a[1].round(2),v[1].round(3),'5分遅れ',np.round(late,3),'位置%',round(p,1),'★線を越えた' if p>=95 and v[j]>=.2 and late[j]>=.2 else '線に届かない','秒',round(time.time()-t0))
