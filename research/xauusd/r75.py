"""75巡目: ほかの市場で説明できない金のずれに、戻る側・続く側で建てる。決めごとは TICK_RESULTS.md"""
import sys,glob,os,numpy as np,pandas as pd,r74,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import rates
from r64 import pnl,sh
from r72 import light
from r73 import band
from r74 import at,tgt,A0,A2
HS=(24,48,96,192,384);WN=1000
def hour(c):
    d=pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f'{g.R}mk/{c}_*.csv')) if os.path.getsize(p)>50]).drop_duplicates('timestamp').sort_values('timestamp');d=d[(d.high>d.low)|(d.close!=d.close.shift())];return pd.Series(np.log(d.close.values),index=d.timestamp.values+3600000)
def gold(D):
    o=[]
    for k,(a,b) in dict(old=('2014-01-01','2021-07-01'),**{'22':('2021-07-01','2023-01-01')},now=('2023-01-01','2026-12-02')).items():
        q=D[k];i=(q['ms']>=pd.Timestamp(a).value//10**6)&(q['ms']<pd.Timestamp(b).value//10**6);h=q['ms'][i]//3600000;c=np.log(q['C'][i]);e=np.r_[h[1:]!=h[:-1],True];o.append(pd.Series(c[e],index=(h[e]+1)*3600000))
    return pd.concat(o)
def resid(G,X):
    Z=pd.concat([G.rename('g')]+[x.rename(i) for i,x in enumerate(X)],axis=1,join='inner').dropna();R=Z.diff().iloc[1:];y,x=R['g'].values,np.c_[np.ones(len(R)),R.iloc[:,1:].values];n=len(y);e=np.full(n,np.nan);s=np.full(n,np.nan);A=np.zeros((x.shape[1],)*2);b=np.zeros(x.shape[1]);yy=0.
    for t in range(n):
        if t>=WN:
            if t%WN==0: q=slice(t-WN,t);A=x[q].T@x[q];b=x[q].T@y[q];yy=y[q]@y[q]
            B=np.linalg.solve(A,b);e[t]=y[t]-x[t]@B+B[0]*0;s[t]=np.sqrt(max(yy-b@B,1e-18)/WN);u=t-WN;A=A-np.outer(x[u],x[u]);b=b-x[u]*y[u];yy-=y[u]**2
        A=A+np.outer(x[t],x[t]);b=b+x[t]*y[t];yy+=y[t]**2
    e=pd.Series(e,index=R.index);s=pd.Series(s,index=R.index);return sum((e.rolling(h).sum()/(s*h**.5)).clip(-2,2) for h in HS)/len(HS)
f=lambda D,w,a,b,c=200.,s=False:round(sh(pnl(D,w,r74.DF,a,b,c,s)),2)
def rnd(L): return f(DD['now'],band(tgt(at(SG,DD['now']['ms'],int(L)),DD['now']),DD['now']['N'],DD['now']['st'],MM),'2023-01-31','2026-12-01')
if __name__=='__main__':
    r74.DF=rates();D={k:light(k) for k in('old','22','now')};G=gold(D);G=G[~G.index.duplicated()];M={c:hour(c) for c in('eurusd','audusd','usdjpy','xagusd')};R={}
    for nm,cs in(('通貨',('eurusd','audusd','usdjpy')),('通貨+銀',tuple(M))):
        z=resid(G,[M[c] for c in cs]).dropna();print(nm,'足',len(z),pd.to_datetime(z.index[0],unit='ms'),'zの散らばり',round(float(z.std()),2),'平均',round(float(z.mean()),2),flush=True)
        for sg,s in(('戻る',-1),('続く',1)):
            U={k:np.nan_to_num(at(s*z,D[k]['ms'])) for k in D};q=D['old'];j=(q['ms']>=pd.Timestamp(A0).value//10**6)&(q['ms']<pd.Timestamp(A2).value//10**6)&(q['N']>0);m=.25*float(np.abs(U['old'][j]).mean());W={k:band(tgt(U[k],D[k]),D[k]['N'],D[k]['st'],m) for k in D};r=r74.rep(D,W,'2023-01-31');R[nm,sg]=(r,s*z,m,W);print(nm,sg,'以前',r[0],r[1],'費用0',r[2],'21-22',r[3],flush=True)
    k=max(R,key=lambda k:R[k][0][0]);r,SG,MM,W=R[k];DD=D;y=pnl(D['now'],W['now'],r74.DF,'2023-01-31','2026-12-01',200.);y0=pnl(D['now'],np.load(g.R+'rb_sig.npz')['w'],r74.DF,'2023-01-31','2026-12-01',200.);print('選んだ形',k,'今の組との相関',round(float(y.corr(y0)),2),flush=True)
    L=np.unique(np.linspace(20,3000,int(sys.argv[1]) if len(sys.argv)>1 else 2000).astype(int))
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(rnd,L,chunksize=10)))
    p=float((z<r[1]['全']).mean()*100);print('ずらした比較',len(z),'中央',round(float(np.median(z)),2),'順位',round(p,1));print('★' if r[1]['全']>=.7 and sum(r[1][k]>0 for k in r[1] if k!='全')>=4 and r[3]>0 and p>=95 else '通過なし');print('終了')
