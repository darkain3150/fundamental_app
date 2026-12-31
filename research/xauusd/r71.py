"""71巡目: 平均との差から費用を引いて選ぶ。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,r70,r60,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import load,SEG
from r70 import sh,f,MS
def setup():
    r70.prep();n=r70.W.reindex(r70.DD).bfill(axis=1).ffill(axis=1);w=n.values   # 建てる時刻の値幅(その日の中の欠けは同じ日の値)
    for i,c in enumerate(r70.COL): a=r70.ACT[:,i];r70.G[a,i]-=(400./w[a,c[1]]).astype('f4')
    assert np.isfinite(r70.G).all()
def choose(m):
    DD,G,ACT,COL=r70.DD,r70.G,r70.ACT,r70.COL;a,h=m-pd.DateOffset(months=36),m-pd.DateOffset(months=18);i1=np.asarray((DD>=a)&(DD<h));i2=np.asarray((DD>=h)&(DD<m));s=np.minimum(sh(G[i1]),sh(G[i2]));s=np.where(ACT[i1|i2].sum(0)>=100,np.nan_to_num(s,nan=-np.inf),-np.inf);top=[]
    for i in np.argsort(-s):
        if s[i]<=0 or len(top)==20: break
        x=COL[i]
        if all(COL[j][0]!=x[0] or COL[j][2]!=x[2] or min((x[1]-COL[j][1])%48,(COL[j][1]-x[1])%48)>4 for j in top): top.append(i)
    return top
def play(pk,*a,**k): return r70.play({m:t for m,t in pk.items() if t},*a,**k)
def rnd(seed):
    rng=np.random.default_rng(seed);C=r70.COL;L={c:i for i,c in enumerate(C)};return f(play({m:[L[C[i][0],int(rng.integers(48)),C[i][2]] for i in t] for m,t in PK.items()})['2023-01-31':'2026-11-30'])
if __name__=='__main__':
    setup();PK={m:choose(m) for m in MS};C=r70.COL;r70.SIZE=20;y=play(PK);y0=play(PK,0.);seg={k:f(y[p:str((pd.Timestamp(q)-pd.Timedelta('1D')).date())]) for k,p,q in SEG};v=f(y['2021-10-01':'2022-12-31'])
    print('選んだ数 半年ごと',{str(m.date())[:7]:(sum(C[i][0]%2==0 for i in PK[m]),sum(C[i][0]%2 for i in PK[m])) for m in MS[::6]});print('費用を引いて選ぶ',seg,'費用0',f(y0['2023-01-31':'2026-11-30']),'21-22',v,'2018-04〜2021-09',f(y['2018-04-01':'2021-09-30']),'年ごと',{int(k):f(u) for k,u in y['2018-04-01':].groupby(y['2018-04-01':].index.year)})
    F,ms,w0,st=load('now');yy=r60.daily(r60.run(w0.astype(float),*[F[c].values.astype(float) for c in('bo','bc')],st,np.full(len(F),200.),np.zeros(len(F))),ms);yy.index=pd.DatetimeIndex(yy.index).tz_localize(None);J=y['2023-01-31':].resample('W').sum().to_frame('a').join(yy.resample('W').sum().rename('b'),how='inner');print('今の組との週の相関',round(float(J.corr().iloc[0,1]),2),flush=True)
    with ProcessPoolExecutor(4) as E: z=np.array(list(E.map(rnd,range(int(sys.argv[1]) if len(sys.argv)>1 else 3000),chunksize=5)))
    p=float((z<seg['全']).mean()*100);print('時刻を無作為 中央',round(float(np.median(z)),2),'順位',round(p,1));print('★' if seg['全']>=.7 and sum(seg[k]>0 for k in seg if k!='全')>=4 and v>0 and p>=95 else '通過なし');print('終了')
