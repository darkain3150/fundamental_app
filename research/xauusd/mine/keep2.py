"""122巡目: どの種類の形なら、成績の順番が期間をまたいで残るか。決めごとは TICK_RESULTS.md"""
import os,sys,time,numpy as np,pandas as pd,rb_path;sys.path.insert(0,os.path.dirname(rb_path.HERE));import cells,rb_sig as g
from numba import njit
from multiprocessing import get_context
from score import Box
M=rb_path.M;C=.0086
@njit(cache=True)
def hold(sig,n,st,b,N,w):
    a=0;p=0.
    for i in range(len(w)):
        if i and b[i]!=b[i-1]: p=0.
        if p>0:
            a+=1
            if a>=n: p=0.
        if p==0 and sig[i] and not st[i] and N[i]>0: p=1/N[i];a=0
        w[i]=p
@njit(cache=True)
def trend(x,lv,r,st,b,N,w):
    p=u=pk=0.
    for i in range(len(w)):
        if i and b[i]!=b[i-1]: p=0.
        if p>0:
            pk=max(pk,x[i])
            if pk-x[i]>=r*u: p=0.
        if p==0 and x[i]>lv[i] and not st[i] and N[i]>0: u=N[i];p=1/u;pk=x[i]
        w[i]=p
def roll(v,b,n):
    r=np.full(len(v),np.inf);r[n:]=np.lib.stride_tricks.sliding_window_view(v,n).max(1)[:-1];r[n:][b[n:]!=b[:-n]]=np.inf;return r
def shapes():
    for m in range(0,1440,30):
        if 1020<=m<1110: continue
        for h in(1,2,4,8,16,23): yield 0,(mi==m),h*2,0
    for s in range(12):
        for d in range(5):
            for h in(4,8,23): yield 1,(mi==s*120+30 if s!=8 else mi==1110)&(wd==d),h*2,0     # 17時台は休止なので18:30へ
    for n in(46,92,138,184,276,368,460,552,690,920,1380,1840):
        for r in(.25,.5,.75,1.,1.5,2.): yield 2,None,n,r
def world(j):
    f=np.ones(Gs.shape[1]) if j<0 else np.random.default_rng(122000+j).choice([-1.,1.],Gs.shape[1]);Y=Gs*f-Ks;r=[]
    for I in GR:
        z=[Y[I][:,d] for d in D];z=[y.mean(1)/y.std(1) for y in z];z=[(y-y.mean())/y.std() for y in z];r.append(np.mean([(z[a]*z[c]).mean() for a,c in((0,1),(0,2),(1,2))]))
    return r
if __name__=='__main__':
    t0=time.time();B=Box(M+'lex3_tmp.npz');q=g.ny(B.ms);q=pd.DatetimeIndex(q.tz_localize(None) if q.tz is not None else q);mi=q.hour.values*60+q.minute.values;wd=q.dayofweek.values;wd=np.where((wd==6),0,np.where(mi>=1080,wd+1,wd))   # 18時からは次の営業日
    w=np.zeros(len(B.x));GG=[];KK=[];tag=[];nt=[];z3=np.zeros(3)
    for kind,sig,h,r in shapes():
        for s in(0,1):
            sd=1.-2*s
            if kind<2: hold(sig,h,B.st,B.b,B.N,w)
            else: trend(B.x*sd,roll(B.x*sd,B.b,h),r,B.st,B.b,B.N,w)
            e=(w>0)&np.r_[True,w[:-1]==0];nt.append(np.bincount(B.b[e],minlength=3).min());a=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w*sd,B.dO,B.fin,B.N,B.sc,B.b,z3,B.di,C,a,k);GG.append(a[B.wk]);KK.append(k[B.wk]);tag.append((kind,s))
    nt=np.array(nt);ok=nt>=30;Gs=np.array(GG)[ok];Ks=np.array(KK)[ok];tag=np.array(tag)[ok];db=B.db[B.wk];D=[np.flatnonzero(db==i) for i in range(3)];GR=[np.flatnonzero((tag[:,0]==k)&(tag[:,1]==s)) for k in range(3) for s in(0,1)]
    print('形',len(ok),'回数が足りる',ok.sum(),'最少の回数',nt.min());a=np.array(world(-1))
    with get_context('fork').Pool(4) as P: U=np.array(P.map(world,range(1000),chunksize=25))
    sh=lambda I,d:(Gs-Ks)[I][:,d].mean(1)/(Gs-Ks)[I][:,d].std(1)*252**.5
    for i,I in enumerate(GR): print(('時刻','時刻×曜日','流れ')[i//2],('買い','売り')[i%2],len(I),'一致',a[i].round(3),'95%点',np.percentile(U[:,i],95).round(3),'位置%',round((U[:,i]<a[i]).mean()*100,1),'費用後の平均',[round(float(sh(I,d).mean()),2) for d in D])
    z=(U-U.mean(0))/U.std(0);v=(a-U.mean(0))/U.std(0);print('6つの最高 位置%',round((z.max(1)<v.max()).mean()*100,1),'秒',round(time.time()-t0))
