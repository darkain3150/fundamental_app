"""191巡目: 流れに付く運用が次に出さされる注文の量。決めごとは ../TICK_RESULTS.md。使い方: flow191.py look / flow191.py / flow191.py fx"""
import sys,os
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H]
import numpy as np,pandas as pd,case188 as k8
m=k8.m;nan=np.nan;LAG=[s*x for s in(-1,1) for x in range(10,130,10)];LS=(20,40,60,120,250)
def pos(c,N,x):
    """終値の並び c の次に値段 x が来た時の持ち高(x は終値ごとの仮の値)"""
    o=0
    for L in LS: s=pd.Series(c).rolling(L-1).sum().values;a=(s+x)/L;o=o+np.clip((x-a)/(.5*N*L**.5),-1,1)
    return o/len(LS)
def prep(B):
    T,sv=B.tf(15);c=T.c.values.astype(float);s,e=T.s.values,T.e.values;N=B.N[e];day=sv[s]//1440;last=np.r_[day[1:]!=day[:-1],True];C=c[last];M=N[last];U=day[last]
    p0=pos(C,M,C);up=pos(C,M,C+M)-p0;dn=p0-pos(C,M,C-M);r=lambda v:pd.Series(np.where(M>0,v,nan)).rolling(250).rank(pct=True).values
    return dict(c=c,N=N,e=e,sv=sv[s],day=day,i=np.searchsorted(U,day)-1,C=C,u=r(up),d=r(dn),up=up,dn=dn)
def spots(p):
    i=p['i'];P=np.where(i>=0,p['C'][np.maximum(i,0)],nan);x=(p['c']-P)/np.where(p['N']>0,p['N'],nan);g=np.where(x>=.5,1,np.where(x<=-.5,-1,0));f=pd.Series(g!=0).groupby(p['day']).cumsum().values;return np.where((f==1)&(g!=0),g,0),P
def split(p,g,lag=0):
    """量が上半分か(1/0/欠け)"""
    i=p['i']-lag;ok=(i>=0)&(i<len(p['C']));j=np.clip(i,0,len(p['C'])-1);v=np.where(ok,np.where(g==1,p['u'][j],p['d'][j]),nan);return np.where(np.isfinite(v),(v>.5).astype(float),nan)
def rec(B,p,g,P): return dict(e=p['e'],c=p['c'],sv=p['sv'],sg=g.astype(np.int64),sd=np.abs(p['c']-P),mb=138,sess=p['day'],mx=1,force=np.zeros(len(B.ms),bool))
def job(a):
    S,j=a;B=k8.load(S,15,j);p=prep(B);g,P=spots(p);q=split(p,g);o={}
    def go(x,**k): y,t,bl=k8.go(B,rec(B,p,x,P),**k);t['f']=B.kc[t.E]+B.kc[t.X];t['h']=(B.ms[t.X]-B.ms[t.E])/3600000;t['yr']=pd.to_datetime(B.ms[t.E],unit='ms').year;return y,t,bl,int((x!=0).sum())
    for k,x in(('全部',g),('ホ',g*(q==1)),('残り',g*(q==0))): o[k]=go(x);o[k,'買い'],o[k,'売り']=go(x,side=(1,)),go(x,side=(-1,))
    sm=lambda r:(r[0],len(r[1]),(r[1].p+r[1].f).sum());o['ずらし']=[(sm(go(g*(u==1))),sm(go(g*(u==0)))) for u in(split(p,g,w) for w in LAG)];ok=np.isfinite(q)&(g!=0);v=np.where(g==1,p['up'][np.maximum(p['i'],0)],p['dn'][np.maximum(p['i'],0)])
    return a,o,[round(float(np.nanmedian(v[ok&(q==z)])),3) for z in(1,0)]
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    f=lambda v,n=3:[round(float(a),n) for a in v]
    if 'look' in ARG:
        d=m.bars('A');g=m.engine.Side(m.engine.W+'A.npz');A,B=k8.Base('A',d,g),k8.Base('A',d.iloc[:400001].copy().reset_index(drop=True),g);p,q=prep(A),prep(B);z=len(q['e'])-2;ga,Pa=spots(p);gb,Pb=spots(q)
        a,b=ga*(split(p,ga)==1),gb*(split(q,gb)==1);lim=q['e'][z-1];u,v=k8.go(A,rec(A,p,a,Pa))[1],k8.go(B,rec(B,q,b,Pb))[1];u,v=u[u.X<lim],v[v.X<lim];print('合図',int((b[:z]!=0).sum()),'食い違い',int((a[:z]!=b[:z]).sum()),'取引',len(u),len(v),int((np.abs(u[['D','E','X','e','x']].values-v[['D','E','X','e','x']].values)>1e-9).any(1).sum()) if len(u)==len(v) else -1)
        bad=0;n=0;U=np.unique(p['day'])                                                     # 別の書き方: 1日ずつ、その場で計算
        def one(C,N,x): return np.mean([np.clip((x-np.append(C[len(C)-L+1:],x).mean())/(.5*N*L**.5),-1,1) for L in LS])
        for t in np.random.default_rng(0).choice(np.arange(600,len(U)),300,replace=False):
            C=p['C'][:t];i=np.flatnonzero(p['day']==U[t]);N=p['N'][np.flatnonzero(p['day']==U[t-1])[-1]]
            if not (N>0 and (p['N'][i]>0).all()): continue
            x=(p['c'][i]-C[-1])/p['N'][i];h=np.flatnonzero(np.abs(x)>=.5);w=np.zeros(len(i),int)
            if len(h): w[h[0]]=int(np.sign(x[h[0]]))
            n+=1;bad+=not((w==ga[i]).all() and abs(one(C,N,C[-1]+N)-one(C,N,C[-1])-p['up'][t-1])<1e-9 and abs(one(C,N,C[-1])-one(C,N,C[-1]-N)-p['dn'][t-1])<1e-9)
        print('別計算との食い違い',bad,'/',n);sys.exit()
    J=range(7) if 'fx' in ARG else [-1];G=[m.engine.Side(m.engine.W+s+'.npz') for s in'AB']
    with ProcessPoolExecutor(3) as Q: Z=list(Q.map(job,[(s,j) for s in'AB' for j in J]))
    R={a:o for a,o,_ in Z};import pickle;pickle.dump(R,open(m.M+('flow191fx.pkl' if 'fx' in ARG else 'flow191.pkl'),'wb'));print('量の中央(上半分, 下半分)',{a:c for a,_,c in Z})
    te=lambda ys:round(float((lambda v:v.mean()/(v.std()+1e-12)*len(v)**.5)(np.concatenate([y[g.wk] for y,g in zip(ys,G)]))),2);sh=lambda ys:f([g.whole(y) for y,g in zip(ys,G)],2)
    def gain(ys):
        o=[]
        for k in(0,1): z=G[1-k];o.append(round(G[k].gain(ys[k],(z.c[z.wk].std(),ys[1-k][z.wk].std()+1e-12)),3))
        return o
    pre={}
    for k in[x for a in('全部','ホ','残り') for x in(a,(a,'買い'),(a,'売り'))]:
        t=[pd.concat([R[s,j][k][1] for j in J]) for s in'AB'];y=[sum(R[s,j][k][0] for j in J)/len(J) for s in'AB'];pre[k]=np.array([(a.p+a.f).mean() for a in t]);x=()
        if isinstance(k,str): x=('候補2への差',gain(y),'相関',f([np.corrcoef(a[g.wk],g.c[g.wk])[0,1] for a,g in zip(y,G)],2),'保有h',f([a.h.median() for a in t],0),'合図',[sum(R[s,j][k][3] for j in J) for s in'AB'])
        if k=='ホ': sy=np.array([[g.whole(sum(R[s,j]['ずらし'][q][0][0] for j in J)/len(J)) for q in range(24)] for s,g in zip('AB',G)]);x+=('年率の位置(低い方)',round(float((sy.min(0)<min(g.whole(a) for a,g in zip(y,G))).mean()*100)),'ずらし中央',f(np.median(sy,1),2))
        print(k,'回数',[len(a) for a in t],'1回N後',f([a.p.mean() for a in t],4),'前',f(pre[k],4),'勝率',f([(a.p>0).mean() for a in t],2),'年率',sh(y),'÷誤差',te(y),*x,flush=True)
    dv=pre['ホ']-pre['残り'];b=np.array([[(lambda P:P[0]-P[1])([sum(R[s,j]['ずらし'][q][w][2] for j in J)/max(1,sum(R[s,j]['ずらし'][q][w][1] for j in J)) for w in(0,1)]) for q in range(24)] for s in'AB']);print('差(ホ-残り、費用前)',f(dv,4),'位置',[round(float((b[i]<dv[i]).mean()*100)) for i in(0,1)],'ずらし中央・95%',f(np.median(b,1),4),f(np.percentile(b,95,axis=1),4))
