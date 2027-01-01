"""125巡目: 使っていない市場の1時間足で、向きが期間をまたいで残るか。決めごとは TICK_RESULTS.md"""
import os,sys,glob,numpy as np,pandas as pd,rb_path;sys.path.insert(0,os.path.dirname(rb_path.HERE));import cells,rb_sig as g
from numba import njit
from score import Box
from ext124 import sr,stat
M=rb_path.M;C=.0086;NM=dict(coppercmdusd='銅',xptcmdusd='プラチナ',xpdcmdusd='パラジウム',gascmdusd='ガス',gbpusd='ポンド',usdcad='加ドル',nzdusd='NZドル',usdchf='フラン',btcusd='ビットコイン')
def hour(c):
    d=pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f'{g.R}mk/{c}_*.csv')) if os.path.getsize(p)>50]);d.columns=[x.lower() for x in d.columns];d=d.drop_duplicates('timestamp').sort_values('timestamp');d=d[(d.high>d.low)|(d.close!=d.close.shift())];return pd.Series(d.close.values,index=d.timestamp.values+3600000)
@njit(cache=True)
def band(v,b,w):
    p=0.
    for i in range(len(v)):
        if i and b[i]!=b[i-1]: p=0.
        if np.isnan(v[i]): p=0.
        elif abs(v[i]-p)>=.25 or v[i]*p<0: p=v[i]
        w[i]=p
def sz(s,n):
    d=np.log(s).diff(n);return (d/((d**2).rolling(500,min_periods=400).mean()**.5).shift()).clip(-2,2)/2
def asof(s,ms,lag=0):
    i=np.searchsorted(s.index.values,ms,side='right')-1-lag;j=np.maximum(i,0);return np.where((i>=0)&(ms-s.index.values[j]<=72*36e5),s.values[j],np.nan)
def forms(B):
    h=np.flatnonzero(B.ms%3600000==0);ms=B.ms[h];gx=pd.Series(B.x[h].astype(float),index=ms);S={}     # 金は節目の中値(1時間ごと)
    i24=sz(gx,24)
    for c,n in NM.items():
        s=hour(c)
        for k in(4,24,120): S[n,f'{k}時間']=asof(sz(s,k),B.ms)
        S[n,'金との差']=asof(sz(s,24),B.ms)-asof(i24,B.ms)
    return S
def rows(B,S):
    on=B.ms%3600000==0;G=[];K=[];W=[];w=np.zeros(len(B.x))
    for v in S.values():
        z=pd.Series(np.where(on,v,np.nan)).ffill(limit=1).values;band(np.clip(z,-1,1),B.b,w);u=np.where(B.N>0,w/np.where(B.N>0,B.N,1),0.);a=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(u,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,a,k);G.append(a);K.append(k);W.append(u)
    return np.array(G),np.array(K),np.array(W)
def run(B,S,rows=rows,seed=125):
    G,K,W=rows(B,S);D=[np.flatnonzero(B.wk&(B.db==i)) for i in range(3)];ok=np.array([all((G[j][d]!=0).mean()>.5 for d in D) for j in range(len(G))]);print('3期間とも値がある形',ok.sum(),'/',len(ok));G,K,W=G[ok],K[ok],W[ok];nm=[k for k,o in zip(S,ok) if o]
    bar=np.array([ (B.dO[(B.b==i)&(B.N>0)]/B.N[(B.b==i)&(B.N>0)]).mean() for i in range(3)]);m=bar[B.b]*B.N                     # 足ごとの平均の上げ下げ
    X=np.array([G[j]-np.bincount(B.di,W[j]*m,minlength=B.nd) for j in range(len(G))]);t,z=stat(X,D);rng=np.random.default_rng(seed);U=np.array([stat(X*rng.choice([-1.,1.],B.nd),D)[0] for _ in range(1000)]);print('残り方',round(t,3),'95%点',np.percentile(U,95).round(3),'位置%',round((U<t).mean()*100,1))
    ck=[round(float(sr(-K[:,d].mean(0)*0+(G[:,d]-K[:,d]).mean(0))),2) for d in D]
    for i,n in enumerate(nm): print(*n,z[:,i].round(2),'費用(年率シャープ)',[round(float(K[i][d].mean()/G[i][d].std()*252**.5),2) for d in D])
    o=[]
    for h in range(3):
        s=np.sign(z[[x for x in range(3) if x!=h]].sum(0));d=D[h];o.append((round(float(sr((s[:,None]*X[:,d]).mean(0))),2),round(float(sr((s[:,None]*G[:,d]-K[:,d]).mean(0))),2)))
    print('他の2期間が決めた向きの平均: (費用前, 費用後)',o);return G,K,W,z
if __name__=='__main__':
    B=Box(M+'lex3_tmp.npz');print('節目の間隔(分)',np.median(np.diff(B.ms))/6e4,'x',B.x[:2],'O',B.O[:2])
    for c,n in NM.items(): s=hour(c);print(n,len(s),pd.to_datetime(s.index[0],unit='ms').date(),pd.to_datetime(s.index[-1],unit='ms').date(),'最大の空き(日)',round(np.diff(s.index.values).max()/864e5,1))
    run(B,forms(B))
