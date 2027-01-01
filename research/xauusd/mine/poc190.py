"""190巡目: 前日の最多価格への押し × 先物の建玉の向き。決めごとは ../TICK_RESULTS.md。使い方: poc190.py look / poc190.py / poc190.py fx"""
import sys,os
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/../../fx']
import numpy as np,pandas as pd,case188 as k8,fx
from numba import njit
m=k8.m;nan=np.nan;OFF=[s*x/10 for s in(-1,1) for x in range(3,15)];ROLL=[k for k in range(-312,313,26) if k];D=pd.Timestamp
@njit(cache=True)
def poc(h,l,N,day,bw=.05):
    """各足で使える「前の日」の最多価格。日の途中の値は使わない"""
    n=len(h);o=np.full(n,np.nan);s=0;P=np.nan
    while s<n:
        t=s
        while t<n and day[t]==day[s]: t+=1
        o[s:t]=P
        if N[s]>0:
            b=bw*N[s];lo=l[s:t].min();K=int((h[s:t].max()-lo)/b)+2;Q=np.zeros(K)
            for j in range(s,t):
                p=(l[j]-lo)/b;q=max((h[j]-lo)/b,p+1e-9)
                for k in range(int(p),min(K-1,int(q))+1): Q[k]+=(min(q,k+1)-max(p,k))/(q-p)
            S=2*Q;S[1:]+=Q[:-1];S[:-1]+=Q[1:];P=lo+(S.argmax()+.5)*b
        else: P=np.nan
        s=t
    return o
def cot(k):
    """純建玉÷総建玉の4週前との差と、使える日。k=金 か 通貨名"""
    x=pd.read_csv(fx.W+'fxd/cot178.csv');x=x[x.k==k];x=x.assign(d=pd.to_datetime(x.d)).drop_duplicates('d').set_index('d').sort_index();r=(x.l.astype(float)-x.s.astype(float))/x.o.astype(float);a=r.index+pd.Timedelta(days=6)
    a=pd.DatetimeIndex([D(2013,11,12) if D(2013,10,1)<=t<=D(2013,10,29) else D(2019,3,12) if D(2018,12,24)<=t<=D(2019,2,26) else u for t,u in zip(r.index,a)]);return np.sign(r-r.shift(4)).values,a
def at(v,a,ms):
    """足の終わりの時点で使える値(ロンドン12:00 から)"""
    u=(pd.DatetimeIndex(a)+pd.Timedelta(hours=12)).tz_localize('Europe/London').tz_convert('UTC').values.astype('datetime64[ms]').astype(np.int64);i=np.searchsorted(u,ms,'right')-1;ok=(i>=0)&(ms-u[np.maximum(i,0)]<=21*86400000);return np.where(ok,v[np.maximum(i,0)],nan)
def prep(B,j):
    T,sv=B.tf(15);o,h,l,c=(T[x].values.astype(float) for x in'ohlc');s,e=T.s.values,T.e.values;N=B.N[e];P=poc(h,l,N,sv[s]//1440)
    D1,_=B.tf(1440);d=D1.c.values.astype(float);up=B.asof(e,D1,np.sign(d-k8.sma(d,200)))
    H4,_=B.tf(240);hh,ll=H4.h.values.astype(float),H4.l.values.astype(float);q=[]
    for x,z in((hh,1),(ll,-1)):
        v=k8.piv(x,3,z);i=np.flatnonzero(np.isfinite(v));g=np.full(len(v),nan);g[i[1:]]=np.sign(v[i[1:]]-v[i[:-1]]);q.append(k8.ff(g))
    st=B.asof(e,H4,np.where((q[0]==1)&(q[1]==1),1.,np.where((q[0]==-1)&(q[1]==-1),-1.,0.)))
    w=B.asof(e,D1,np.sign(d-k8.lag(d,20)));k,f=('金',1) if j<0 else [(x.replace('usd','').upper(),1 if x.endswith('usd') else -1) for x in [fx.PAIR[j].lower()]][0];v,a=cot(k)
    return dict(c=c,h=h,l=l,N=N,P=P,t=np.where((up==1)&(st==1),1,np.where((up==-1)&(st==-1),-1,0)),e=e,sv=sv[s],w=w,f=f,v=v,a=a,ms=B.ms[e]+300000)
def spots(p,off=0.):
    P=p['P']+off*p['N'];c=p['c'];b=k8.lag(c);return np.where((p['t']==1)&(b>P)&(p['l']<=P)&(c>P),1,np.where((p['t']==-1)&(b<P)&(p['h']>=P)&(c<P),-1,0))
def rec(B,p,sg): return dict(e=p['e'],c=p['c'],sv=p['sv'],sg=sg.astype(np.int64),sd=1.5*p['N'],tm=1,mA=1.5,A=p['N'],mb=460,force=np.zeros(len(B.ms),bool))
def job(a):
    S,j=a;B=k8.load(S,15,j);p=prep(B,j);s=spots(p);o={};z=lambda r=0:p['f']*at(np.roll(p['v'],r),p['a'],p['ms']);V=z();F={'ハ':s,'ニ':s*(V==s),'残り':s*(V==-s),'流れ':s*(p['w']==s),'流れの残り':s*(p['w']==-s)}
    def go(g,**k): y,t,bl=k8.go(B,rec(B,p,g),**k);t['f']=B.kc[t.E]+B.kc[t.X];t['h']=(B.ms[t.X]-B.ms[t.E])/3600000;t['yr']=pd.to_datetime(B.ms[t.E],unit='ms').year;return y,t,bl,int((g!=0).sum())
    for k,g in F.items():
        o[k]=go(g)
        if k in'ハニ残り': o[k,'買い'],o[k,'売り']=go(g,side=(1,)),go(g,side=(-1,))
    sm=lambda r:(r[0],len(r[1]),(r[1].p+r[1].f).sum());o['場所']=[(sm(go(x)),sm(go(x*(V==x)))) for x in(spots(p,f) for f in OFF)];o['建玉']=[(sm(go(s*(u==s))),sm(go(s*(u==-s)))) for u in(z(r) for r in ROLL)]
    ok=np.isfinite(V)&(p['N']>0);x=V[ok];return a,o,(round(float((np.diff(x[x!=0])!=0).sum()/((B.hi-B.lo)/3.156e10)),1),round(float(np.nanmean(V[s!=0]==s[s!=0])),2),round(float((V[ok]==p['w'][ok]).mean()),2))
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    f=lambda v,n=3:[round(float(a),n) for a in v]
    if 'look' in ARG:
        d=m.bars('A');g=m.engine.Side(m.engine.W+'A.npz');A,B=k8.Base('A',d,g),k8.Base('A',d.iloc[:300001].copy().reset_index(drop=True),g);p,q=prep(A,-1),prep(B,-1);z=len(q['e'])-2
        for k in(0,1):
            a,b=(spots(x)*(at(x['v'],x['a'],x['ms'])==spots(x) if k else 1) for x in(p,q));lim=q['e'][z-1];u,v=k8.go(A,rec(A,p,a))[1],k8.go(B,rec(B,q,b))[1];u,v=u[u.X<lim],v[v.X<lim];print('ハニ'[k],'合図',int((b[:z]!=0).sum()),'食い違い',int((a[:z]!=b[:z]).sum()),'取引',len(u),len(v),int((np.abs(u[['D','E','X','e','x']].values-v[['D','E','X','e','x']].values)>1e-9).any(1).sum()) if len(u)==len(v) else -1)
        T,_=A.tf(15);day=p['sv']//1440;U=np.unique(day);bad=n=0                                                     # 別の書き方: 1日ずつ numpy の重なりで数える
        for x in np.random.default_rng(0).choice(U[400:-1],400,replace=False):
            i=np.flatnonzero(day==x);r=np.flatnonzero(day<x);y=np.flatnonzero(day==day[r[-1]]);N=p['N'][y[0]]
            if not N>0: continue
            b=.05*N;lo=p['l'][y].min();E=lo+b*np.arange(int((p['h'][y].max()-lo)/b)+3);H_,L_=p['h'][y][:,None],p['l'][y][:,None];H_=np.maximum(H_,L_+1e-9*b);Q=(np.clip(np.minimum(H_,E[1:])-np.maximum(L_,E[:-1]),0,None)/(H_-L_)).sum(0);S=np.convolve(Q,[1,2,1],'same');n+=1;bad+=abs(lo+(S.argmax()+.5)*b-p['P'][i[0]])>1e-6*N
        print('最多価格の別計算との食い違い',bad,'/',n);v,a=cot('金');t=D(2013,11,1);print('2013-11-01 に使える報告',a[np.searchsorted(a.values,np.datetime64(t),'right')-1]);sys.exit()
    J=range(7) if 'fx' in ARG else [-1];G=[m.engine.Side(m.engine.W+s+'.npz') for s in'AB']
    with ProcessPoolExecutor(3) as Q: Z=list(Q.map(job,[(s,j) for s in'AB' for j in J]))
    R={a:o for a,o,_ in Z};import pickle;pickle.dump(R,open(m.M+('poc190fx.pkl' if 'fx' in ARG else 'poc190.pkl'),'wb'));print('建玉の符号の入れ替わり/年, 合図で向きが合う割合, 4週の値動きと同じ割合',{a:c for a,_,c in Z})
    te=lambda ys:round(float((lambda v:v.mean()/(v.std()+1e-12)*len(v)**.5)(np.concatenate([y[g.wk] for y,g in zip(ys,G)]))),2);sh=lambda ys:f([g.whole(y) for y,g in zip(ys,G)],2)
    def gain(ys):
        o=[]
        for k in(0,1): z=G[1-k];o.append(round(G[k].gain(ys[k],(z.c[z.wk].std(),ys[1-k][z.wk].std()+1e-12)),3))
        return o
    pre={}
    for k in('ハ',('ハ','買い'),('ハ','売り'),'ニ',('ニ','買い'),('ニ','売り'),'残り',('残り','買い'),('残り','売り'),'流れ','流れの残り'):
        t=[pd.concat([R[s,j][k][1] for j in J]) for s in'AB'];y=[sum(R[s,j][k][0] for j in J)/len(J) for s in'AB'];pre[k]=np.array([(a.p+a.f).mean() for a in t]);x=''
        if k in('ハ','ニ'):
            w=0 if k=='ハ' else 1;C=[[[R[s,j]['場所'][q][w] for j in J] for q in range(24)] for s in'AB'];sy=np.array([[g.whole(sum(u[0] for u in C[i][q])/len(J)) for q in range(24)] for i,g in enumerate(G)]);sp=np.array([[sum(u[2] for u in C[i][q])/max(1,sum(u[1] for u in C[i][q])) for q in range(24)] for i in(0,1)]);r=[g.whole(a) for a,g in zip(y,G)]
            x=('位置(低い方)',round(float((sy.min(0)<min(r)).mean()*100)),'ずらし年率の中央',f(np.median(sy,1),2),'費用前の位置',[round(float((sp[i]<pre[k][i]).mean()*100)) for i in(0,1)],'ずらし費用前',f(np.median(sp,1),4),'候補2への差',gain(y),'相関',f([np.corrcoef(a[g.wk],g.c[g.wk])[0,1] for a,g in zip(y,G)],2),'保有h',f([a.h.median() for a in t],0),'合図',[sum(R[s,j][k][3] for j in J) for s in'AB'])
        print(k,'回数',[len(a) for a in t],'1回N後',f([a.p.mean() for a in t],4),'前',f(pre[k],4),'勝率',f([(a.p>0).mean() for a in t],2),'年率',sh(y),'÷誤差',te(y),*x,flush=True)
    dv=pre['ニ']-pre['残り'];b=np.array([[(lambda P:P[0]-P[1])([sum(R[s,j]['建玉'][q][w][2] for j in J)/max(1,sum(R[s,j]['建玉'][q][w][1] for j in J)) for w in(0,1)]) for q in range(24)] for s in'AB'])
    print('建玉の差(ニ-残り、費用前1回N)',f(dv,4),'位置',[round(float((b[i]<dv[i]).mean()*100)) for i in(0,1)],'ずらしの中央・95%',f(np.median(b,1),4),f(np.percentile(b,95,axis=1),4),'| 4週の値動きで代えた差',f(pre['流れ']-pre['流れの残り'],4))
