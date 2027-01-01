"""189巡目: 建値の山と谷。決めごとは ../TICK_RESULTS.md。使い方: valley189.py look(先読み・別計算との照合) / valley189.py(金) / valley189.py fx"""
import sys,os
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H]
import numpy as np,pandas as pd,case188 as k8
from numba import njit
m=k8.m;nan=np.nan;OFF=[s*x/10 for s in(-1,1) for x in range(3,15)]
W=np.exp(-.5*(np.arange(-5,6)/1.5)**2);W/=W.sum()
@njit(cache=True)
def dens(h,l,i,n,hf,b,lo,K):
    """直前 n 本(i を含まない)の滞在時間。lo から幅 b の K 段"""
    D=np.zeros(K)
    for j in range(max(0,i-n),i):
        w=.5**((i-1-j)/hf);p=(l[j]-lo)/b;q=max((h[j]-lo)/b,p+1e-9);a=max(0,int(np.floor(p)));z=min(K-1,int(np.floor(q)))
        for k in range(a,z+1): D[k]+=w*(min(q,k+1)-max(p,k))/(q-p)
    return D
@njit(cache=True)
def valleys(D,S,W,th=.5):
    """ならした分布 S と、谷の一覧(下の頂, 下の端, 上の端, 上の頂。段の番号)"""
    K=len(D);S[:]=0
    for k in range(K):
        if D[k]>0:
            for t in range(-5,6):
                if 0<=k+t<K: S[k+t]+=D[k]*W[t+5]
    V=[];mx=S.max();last=-1
    for k in range(1,K-1):
        if S[k]>S[k-1] and S[k]>=S[k+1] and S[k]>=.4*mx:
            if last>=0:
                t=th*min(S[last],S[k])
                if S[last:k+1].min()<=t:
                    a=last
                    while S[a]>t: a+=1
                    c=k
                    while S[c]>t: c-=1
                    V.append((float(last),a-1+(S[a-1]-t)/(S[a-1]-S[a]),c+1-(S[c+1]-t)/(S[c+1]-S[c]),float(k)))
            last=k
    return V
@njit(cache=True)
def scan(h,l,c,N,W,off,n=1840,hf=460.,bw=.1,th=.7):
    """形イ・形ロの合図。off: 山と谷の位置を値段の向きに off×N ずらす"""
    L=len(c);M=len(off);sg=np.zeros((2,M,L),np.int64);sd=np.full((2,M,L),nan);tp=np.full((2,M,L),nan);K=400;S=np.zeros(K);cnt=np.zeros(M)
    for i in range(n,L):
        if not N[i]>0: continue
        b=bw*N[i];lo=c[i]-b*K/2;V=valleys(dens(h,l,i,n,hf,b,lo,K),S,W,th)
        for a,e1,e2,z in V:
            for q in range(M):
                f=lo+off[q]*N[i]+.5*b;P1,E1,E2,P2=f+a*b,f+e1*b,f+e2*b,f+z*b
                if not E1<c[i]<E2: continue
                cnt[q]+=1;p=c[i-1]
                if E1<p<E2:
                    if h[i]>=E2 and not l[i]<=E1: s=-1
                    elif l[i]<=E1 and not h[i]>=E2: s=1
                    else: continue
                    w=0
                elif P1<=p<=E1: s=1;w=1
                elif E2<=p<=P2: s=-1;w=1
                else: continue
                x=(P2+.1*N[i]-c[i]) if s==-1 else (c[i]-P1+.1*N[i]);t=(c[i]-E1) if s==-1 else (E2-c[i])
                if t>=.5*x: sg[w,q,i]=s;sd[w,q,i]=x;tp[w,q,i]=t
    return sg,sd,tp,cnt
def prep(B):
    T,sv=B.tf(15);h,l,c=(T[x].values.astype(float) for x in'hlc');e=T.e.values;o=scan(h,l,c,B.N[e],W,np.array([0.]+OFF));return T,sv,h,l,c,e,o
def rec(B,P,w,q):
    T,sv,h,l,c,e,(sg,sd,tp,_)=P;return dict(e=e,c=c,sv=sv[T.s.values],sg=sg[w,q],sd=sd[w,q],gab=tp[w,q]/sd[w,q],g=[1],q=[1],mb=184,force=np.zeros(len(B.ms),bool))
def raw(t): return t.p+2*.0086                       # 金の費用前(金利は含む)
def job(a):
    S,j=a;B=k8.load(S,15,j);P=prep(B);o={}
    for w in(0,1):
        for s,side in(('中心',(1,-1)),('買い',(1,)),('売り',(-1,))):
            y,t,bl=k8.go(B,rec(B,P,w,0),side=side);t['h']=(B.ms[t.X]-B.ms[t.E])/3600000;t['rn']=t.risk/B.N[t.E];t['f']=B.kc[t.E]+B.kc[t.X];t['yr']=pd.to_datetime(B.ms[t.E],unit='ms').year;o[w,s]=(y,t,bl,int((P[6][0][w,0]!=0).sum()))
        z=[k8.go(B,rec(B,P,w,q)) for q in range(1,25)];o[w,'ずらし']=[(y,len(t),t.p.sum(),(B.kc[t.E]+B.kc[t.X]).sum()) for y,t,_ in z]
    return a,o,P[6][3]/len(P[4])
def slow(h,l,c,N,i,n=1840,hf=460.,bw=.1):
    """別に書いた素直な計算(1つの足)"""
    b=bw*N[i];lo=c[i]-200*b;D=np.zeros(400);E=lo+b*np.arange(401)
    for j in range(i-n,i):
        r=max(h[j]-l[j],1e-9*b);D+=.5**((i-1-j)/hf)*np.clip(np.minimum(l[j]+r,E[1:])-np.maximum(l[j],E[:-1]),0,None)/r
    S=np.convolve(D,W,'same');pk=[k for k in range(1,399) if S[k]>S[k-1] and S[k]>=S[k+1] and S[k]>=.4*S.max()];x=E[:-1]+b/2;res=[]
    for a,z in zip(pk,pk[1:]):
        t=.7*min(S[a],S[z]);g=np.flatnonzero(S[a:z+1]<=t)
        if len(g):
            u,v=a+g[0],a+g[-1];res.append((x[a],np.interp(-t,[-S[u-1],-S[u]],[x[u-1],x[u]]),np.interp(t,[S[v],S[v+1]],[x[v],x[v+1]]),x[z]))
    for P1,E1,E2,P2 in res:
        if E1<c[i]<E2:
            p=c[i-1];s=w=0
            if E1<p<E2: s=(-1 if h[i]>=E2 else 0)+(1 if l[i]<=E1 else 0)
            elif P1<=p<=E1: s,w=1,1
            elif E2<=p<=P2: s,w=-1,1
            if s:
                X=P2+.1*N[i]-c[i] if s<0 else c[i]-P1+.1*N[i];t=c[i]-E1 if s<0 else E2-c[i]
                if t>=.5*X: return s,w,X,t
    return 0,0,0.,0.
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    f=lambda v,n=3:[round(float(a),n) for a in v]
    if 'look' in ARG:
        d=m.bars('A');g=m.engine.Side(m.engine.W+'A.npz');cut=300001;A,B=k8.Base('A',d,g),k8.Base('A',d.iloc[:cut].copy().reset_index(drop=True),g);p,q=prep(A),prep(B);z=len(q[5])-2
        for w in(0,1):
            a,b=p[6][0][w,:,:z],q[6][0][w,:,:z];u=k8.go(A,rec(A,p,w,0))[1];v=k8.go(B,rec(B,q,w,0))[1];lim=q[5][z-1];u,v=u[u.X<lim],v[v.X<lim];print('形','イロ'[w],'合図',int((a[0]!=0).sum()),'途中で切った食い違い',int((a!=b).sum()),'取引',len(u),len(v),'食い違い',int((np.abs(u[['D','E','X','e','x']].values-v[['D','E','X','e','x']].values)>1e-9).any(1).sum()) if len(u)==len(v) else -1)
        T,sv,h,l,c,e,(sg,sd,tp,_)=p;N=A.N[e];r=np.random.default_rng(1);I=np.r_[r.choice(np.flatnonzero((sg[:,0]!=0).any(0)),1000,replace=False),r.choice(np.flatnonzero(N[1840:]>0)+1840,1500)];bad=0
        for i in I:
            s,w,X,t=slow(h,l,c,N,i);S=[sg[k,0,i] for k in(0,1)];k=1 if S[1] else 0
            bad+=not(s==S[k] and (s==0 or (w==k and abs(X-sd[k,0,i])<1e-6*N[i] and abs(t-tp[k,0,i])<1e-6*N[i])))
        print('別計算との食い違い',bad,'/',len(I),'合図が両方',int(((sg[0,0]!=0)&(sg[1,0]!=0)).sum()));sys.exit()
    J=range(7) if 'fx' in ARG else [-1];G=[m.engine.Side(m.engine.W+s+'.npz') for s in'AB']
    with ProcessPoolExecutor(3) as Q: Z=list(Q.map(job,[(s,j) for s in'AB' for j in J]))
    R={a:o for a,o,_ in Z};import pickle;pickle.dump(R,open(m.M+('valley189fx.pkl' if 'fx' in ARG else 'valley189.pkl'),'wb'))
    print('谷の中にいる足の割合',{a:round(float(c[0]),2) for a,_,c in Z},'ずらし',round(float(np.mean([c[1:].mean() for *_,c in Z])),2))
    te=lambda ys:round(float((lambda v:v.mean()/(v.std()+1e-12)*len(v)**.5)(np.concatenate([y[g.wk] for y,g in zip(ys,G)]))),2);sh=lambda ys:f([g.whole(y) for y,g in zip(ys,G)],2)
    def gain(ys):
        o=[]
        for k in(0,1): z=G[1-k];o.append(round(G[k].gain(ys[k],(z.c[z.wk].std(),ys[1-k][z.wk].std()+1e-12)),3))
        return o
    for w in(0,1):
        for s in('中心','買い','売り'):
            t=[pd.concat([R[k,j][w,s][1] for j in J]) for k in'AB'];y=[sum(R[k,j][w,s][0] for j in J)/len(J) for k in'AB'];pre=[(a.p+a.f).mean() for a in t];x=''
            if s=='中心':
                C=[[[R[k,j][w,'ずらし'][q] for j in J] for q in range(24)] for k in'AB'];sy=np.array([[g.whole(sum(u[0] for u in C[i][q])/len(J)) for q in range(24)] for i,g in enumerate(G)]);sp=np.array([[sum(u[2]+u[3] for u in C[i][q])/max(1,sum(u[1] for u in C[i][q])) for q in range(24)] for i in(0,1)]);r=[g.whole(a) for a,g in zip(y,G)]
                x=('位置(低い方)',round(float((sy.min(0)<min(r)).mean()*100)),'ずらし中央',f(np.median(sy,1),2),'費用前の位置',[round(float((sp[i]<pre[i]).mean()*100)) for i in(0,1)],'ずらしの費用前',f(np.median(sp,1),4),'ずらしの回数',[int(np.median([sum(u[1] for u in C[i][q]) for q in range(24)])) for i in(0,1)],'候補2への差',gain(y),'相関',f([np.corrcoef(a[g.wk],g.c[g.wk])[0,1] for a,g in zip(y,G)],2),'保有h',f([a.h.median() for a in t],1),'損切りN',f([a.rn.median() for a in t],2),'終わり',[a.w.value_counts(normalize=True).round(2).to_dict() for a in t],'合図',[sum(R[k,j][w,s][3] for j in J) for k in'AB'],'見送り',[sum(R[k,j][w,s][2] for j in J) for k in'AB'])
            print('形','イロ'[w],s,'回数',[len(a) for a in t],'1回N後',f([a.p.mean() for a in t],4),'前',f(pre,4),'勝率',f([(a.p>0).mean() for a in t],2),'年率',sh(y),'÷誤差',te(y),*x,flush=True)
