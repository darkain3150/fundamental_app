"""127巡目: 直近の成績で出番を決める。決めごとは TICK_RESULTS.md。使い方: gate127.py 試す組の数 世界の数"""
import os
S_=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'keep.py'),encoding='utf-8').read()
a_='return g[B.wk]/n,((k-(h-g))[B.wk])/n';assert S_.count(a_)==1;S_=S_.replace('@njit(cache=True)','@njit').replace(a_,'return h[B.wk]/n,k[B.wk]/n')          # 上げ下げの分を引かない損益と、費用だけ
i_=S_.index("    db=B.db[B.wk];q=A[ID]");exec(compile(S_[:i_].replace('lex5_tmp','lex127_tmp'),os.path.abspath(__file__)+'.keep','exec'))
sr=lambda y:y.mean()/(y.std()+1e-12)*252**.5
LB=(1,3,6);BL=20
def blocks():
    o=[]
    for d in D:
        n=len(d)//BL;o.append([d[i*BL:(i+1)*BL if i<n-1 else len(d)] for i in range(n)])
    return o
def weights(T,sd):
    """T: 組×区切りの直近の損益(1期間)。戻り: 9形×組×区切りの重み"""
    n,nb=T.shape;c=np.concatenate([np.zeros((n,1),'f4'),np.cumsum(T,1)],1);W=np.zeros((9,n,nb),'f4')
    for a,L in enumerate(LB):
        for b in range(L,nb):
            s=c[:,b]-c[:,b-L];W[a,:,b]=s>0;W[3+a,:,b]=np.sign(s)
            for side in(0,1):
                I=SI[side];k=max(len(I)//20,1);W[6+a,I[np.argpartition(-s[I],k)[:k]],b]=1
    return W
def play(Y,P,bl,f=None):
    """Y: 決める損益(組×日)、P: 受け取る損益の一覧。戻り: 受け取る損益ごとに 9形×日(重みの合計で割る前の、組の数で割った平均)"""
    out=[np.zeros((9,Y.shape[1])) for _ in P]
    for B_ in bl:
        T=np.stack([Y[:,d]@(np.ones(len(d),'f4') if f is None else f[d]) for d in B_],1);W=weights(T,None)
        for b,d in enumerate(B_):
            for o,p in zip(out,P):
                v=(W[:,:,b]@p[:,d])/(len(Y) if True else 1);v[6:]*=20;o[:,d]=v if f is None else v*f[d]
    return out
def world(s):
    f=np.random.default_rng([127,s]).choice(np.array([-1,1],'f4'),Xr.shape[1]);o=play(Xr,[Xr],BK,f)[0][REL];return [[sr(o[i][d[LB[i%3]*BL:]]) for d in D] for i in range(6)]
REL=[0,1,2,6,7,8]
if __name__=='__main__':
    SI=[np.flatnonzero(q_==s) for q_ in [A[ID][:,1]] for s in(0,1)];db=B.db[B.wk];D=[np.flatnonzero(db==i) for i in range(3)];BK=blocks();H=G[ID].astype('f4');KK=K[ID].astype('f4');N_=H-KK;print('買い',len(SI[0]),'売り',len(SI[1]),'日',[len(d) for d in D],'区切り',[len(b) for b in BK])
    full=lambda p:[round(float(sr(p.mean(0)[d])),2) for d in D];print('全部を出す 費用前',full(H),'費用後',full(N_),'| 買いだけ 費用前',full(H[SI[0]]),'後',full(N_[SI[0]]),'| 売りだけ',full(H[SI[1]]),full(N_[SI[1]]))
    nm=[f'{a} {L*BL}日' for a in('プラスだけ','逆も持つ','上位5%') for L in LB]
    U=[None];g_=play(N_,[H,KK],BK);hh,kk=g_
    for i,n in enumerate(nm):
        L=LB[i%3]*BL;r=[];
        for d in D:
            e=d[L:];k=kk[i][e] if not 3<=i<6 else np.repeat(KK.mean(0)[None],1,0)[0][e];r.append((round(float(sr(hh[i][e])),2),round(float(sr(hh[i][e]-k)),2)))
        print(n,'(費用前, 費用後)',r)
    # 向きだけを直近の平均で選ぶ
    for L in LB:
        r=[]
        for d,bl in zip(D,BK):
            z=np.zeros((2,N_.shape[1]))
            for side in(0,1):
                m=N_[SI[side]].mean(0);h=H[SI[side]].mean(0)
                for b in range(L,len(bl)):
                    if m[np.concatenate(bl[b-L:b])].sum()>0: z[0,bl[b]]+=h[bl[b]];z[1,bl[b]]+=m[bl[b]]
            e=d[L*BL:];r.append((round(float(sr(z[0,e])),2),round(float(sr(z[1,e])),2)))
        print('向きだけ選ぶ',L*BL,'日 (費用前, 費用後)',r)
    Xr=N_.copy()
    for side in(0,1): Xr[SI[side]]-=Xr[SI[side]].mean(0)
    Xr/=Xr.std(1)[:,None];del H,KK,N_
    o=play(Xr,[Xr],BK)[0][REL];a=np.array([[sr(o[i][d[LB[i%3]*BL:]]) for d in D] for i in range(6)])
    with mp.get_context('fork').Pool(4) as P: U=np.array(P.map(world,range(nw),chunksize=4))
    m,v=U.mean((0,)),None;S=U.mean(2);s=a.mean(1);z=(S-S.mean(0))/S.std(0);t=(s-S.mean(0))/S.std(0)
    for i,n in enumerate([nm[j] for j in REL]): print('残り:',n,a[i].round(2),'平均',s[i].round(2),'無作為 中央',np.median(S[:,i]).round(2),'95%点',np.percentile(S[:,i],95).round(2),'位置%',round(float((S[:,i]<s[i]).mean()*100),1))
    print('6形の最高(標準化)',t.max().round(2),'位置%',round(float((z.max(1)<t.max()).mean()*100),1),'秒',round(time.time()-t0))
