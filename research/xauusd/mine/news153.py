"""153巡目: 指標の後、ドルに遅れて金が動くか。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,rb_path,cells,feat,judge
from score import Box
B=Box(rb_path.M+'lex3_tmp.npz');ms,b,n,x=B.ms,B.b,len(B.ms),B.x.astype(float);H=3600000;sr=lambda y:y.mean()/(y.std()+1e-12)*252**.5;P=[B.wk&(B.db==i) for i in range(3)]+[B.wk]
q=pd.DatetimeIndex(feat.g.ny(ms));q=q.tz_localize(None) if q.tz is not None else q;mi=np.asarray(q.hour*60+q.minute)
h0=(ms[0]//H-3000)*H;grid=np.arange(h0,ms[-1]+H,H);px={}
for c,s in(('eurusd',-1),('audusd',-1),('usdjpy',1)): t,v=feat.hour(c);px[c]=s*np.log(feat.asof(t,v.values.astype(float),grid))
U=pd.DataFrame(px).mean(axis=1,skipna=False).values;gx=np.log(feat.asof(ms,x,grid,old=72*H));du,dg=np.diff(U,prepend=np.nan),np.diff(gx,prepend=np.nan);mv=(du!=0)&(dg!=0)&np.isfinite(du)&np.isfinite(dg);a=pd.DataFrame(dict(u=du,g=dg))[mv];be=(a.u*a.g).rolling(1000).sum()/(a.u**2).rolling(1000).sum();beta=pd.Series(np.nan,index=range(len(grid)));beta[be.index]=be.values;beta=beta.ffill().values
ix=lambda t:((t-h0)//H).astype(int)
def sig(i,rel):
    """i: 建てる節目、rel: 発表の時刻。戻り: A と B の向き"""
    e,s=ix(ms[i]),ix(rel);u=U[e]-U[s];r=(gx[e]-gx[s])-beta[s]*u;return np.nan_to_num(np.array([-np.sign(u),-np.sign(r)]))
st=B.st;s0=np.flatnonzero(st&np.r_[True,~st[:-1]|(b[1:]!=b[:-1])]);en=[];rl=[]
for s in s0:
    e=s
    while e<n and st[e] and b[e]==b[s]: e+=1
    if e-s<2 or e>=n or b[e]!=b[s]: continue
    r=ms[s]+H
    while e<n and (ms[e]%H or st[e]): e+=1
    if e<n and b[e]==b[s] and ms[e]-r<=3*H: en.append(e);rl.append(r)
en,rl=np.array(en),np.array(rl);print('発表の数',[int((b[en]==i).sum()) for i in range(3)],'建てる時刻',dict(zip(*np.unique(mi[en],return_counts=True))),'発表からの時間',np.unique((ms[en]-rl)/H,return_counts=True))
iN=np.where(B.N>0,1/np.where(B.N>0,B.N,1),0.)
def book(i,d):
    w=np.zeros(n)
    for L in(14,46,138):
        for k,v in zip(i,d):
            z=min(k+L,n);z=k+int((b[k:z]==b[k]).sum());w[k:z]+=v/3
    return w*iN
def run(w): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,.0086,g,k);return g,k
F=lambda v:[round(float(sr(v[p])),2) for p in P];D=sig(en,rl);c=judge.cand2(B);cn=run(c);cn=cn[0]-cn[1];print('検査 候補2',F(cn));R=[]
for t,d in zip('AB',D): g,k=run(book(en,d));R.append((g,k));print(t,'買いの割合',(d>0).mean().round(2),'向きなし',int((d==0).sum()),'費用前',F(g),'費用後',F(g-k),'候補2との相関',np.corrcoef(g-k,cn)[0,1].round(2))
# 比べる相手: 発表のない日の、同じ時刻
used=set((ms[en]//86400000).tolist());rng=np.random.default_rng(153);lag=ms[en]-rl;pool=[]
for e,l in zip(en,lag): m=np.flatnonzero((mi==mi[e])&(b==b[e])&~st);pool.append(np.array([i for i in m if ms[i]//86400000 not in used]))
W=np.zeros((1000,2))
for j in range(1000):
    i=np.array([rng.choice(p) for p in pool]);o=np.argsort(i);d=sig(i,ms[i]-lag)
    for a_ in(0,1): g,k=run(book(i[o],d[a_][o]));W[j,a_]=sr(g[B.wk])
for a_,t in enumerate('AB'): v=sr(R[a_][0][B.wk]);print(t,'全体の費用前',round(float(v),2),'比べる相手の中央',np.median(W[:,a_]).round(2),'95%点',np.percentile(W[:,a_],95).round(2),'位置%',round((W[:,a_]<v).mean()*100,1))
