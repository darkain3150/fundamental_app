"""100巡目: 論文 2511.08571 の傾きと勢いの形。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,base,ext2,rb_sig as g
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from r64 import pnl
@njit
def walk(C,N,nd,sh,ok):
    """nd: その日の最初の足か。sh: 前日の終値までで決めた大きさ(0〜1、建てない日は0)。ok: 1-p<=0.5"""
    n=len(C);w=np.zeros(n);p=0.;e=pk=u=0.;age=0;k=0;why=np.zeros(4)
    for i in range(n):
        if nd[i]:
            if p>0:
                age+=1
                if age>=30: p=0.;why[2]+=1
                elif not ok[i]: p=0.;why[3]+=1
            elif sh[i]>0 and N[i]>0: p=sh[i]/N[i];e=pk=C[i-1];u=N[i];age=0;k+=1
        w[i]=p
        if p>0:
            pk=max(pk,C[i])
            if C[i]<=e-2*u: p=0.;why[0]+=1
            elif C[i]<=pk-1.5*u: p=0.;why[1]+=1
    return w,k,why
def days(D):
    X={}
    for k in('old','22','now'):
        z=g.ny(D[k]['ms']);z=pd.DatetimeIndex(z.tz_localize(None) if z.tz is not None else z);X[k]=(z+pd.Timedelta('7h')).normalize()
    s=pd.concat([pd.Series(D[k]['C'].astype(float),index=X[k]) for k in X]);s=s.groupby(level=0).agg(['last','size']);s=s[(s['size']>=60)&(s.index.dayofweek<5)]['last'];return X,s
def make(D):
    X,s=days(D);print('日数',len(s),'最大の空き',int(s.index.to_series().diff().dt.days.max()));y=np.log(s);S={k:0. for k in D};K={k:[] for k in D}
    for L in(5,10,20):
        d=y.ewm(span=L,adjust=False).mean().diff();z=((d-d.rolling(250).mean())/d.rolling(250).std()).clip(-3,3);p=.6*(z+3)/6+.4*(s>s.shift(50)).where(s.shift(50).notna());a=pd.DataFrame({'sh':((p-.5)/.5).where((p>=.52)&(d>0),0.).clip(0,1),'ok':(1-p<=.5)}).where(p.notna(),0.).shift()
        for k in D:
            A=a.reindex(X[k]);nd=np.r_[False,X[k][1:]!=X[k][:-1]]&(X[k].dayofweek.values<5)&A.sh.notna().values;w,c,q=walk(D[k]['C'].astype(float),np.nan_to_num(D[k]['N']).astype(float),nd,np.nan_to_num(A.sh.values.astype(float)),np.nan_to_num(A.ok.values.astype(float))>0);S[k]=S[k]+w/3;K[k].append((L,c,q.astype(int).tolist()))
    for k in D: print(k,'(長さ,回数,[損切り,追う損切り,30日,勢いが消えた])',K[k],'持っている時間',round(float((S[k]>0).mean()),2))
    return S
if __name__=='__main__':
    dff,D,U,V,W=base.get();ext2.dff,ext2.D=dff,D;S=make(D);cs=1/pnl(D['old'],S['old'],dff,ext2.A0,ext2.A2,.0053,True).std()
    o,seg,v=ext2.rep('1 単独',S);b=ext2.rep('元の組',W);r=ext2.rep('2 足す',{k:W[k]+cs*S[k] for k in D});ext2.rep('(参考)ずっと買い',{k:np.where(D[k]['N']>0,1/np.where(D[k]['N']>0,D[k]['N'],1),0.) for k in D})
    q=[pnl(D['now'],x,dff,'2023-04-01','2026-12-01',200.) for x in(S['now'],W['now'])];print('1と組の相関',round(float(q[0].corr(q[1])),2),'2の判定','★' if r[0][0]>b[0][0] and r[0][1]>b[0][1] and r[1]['全']>b[1]['全'] and r[2]>b[2] else '通過なし')
    ext2.W0=S['now'];L=np.linspace(5*276,250*276,800).astype(int).tolist()
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(ext2.rnd,L,chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('1 ずらした比較 中央',round(float(np.median(z)),2),'順位',round(p,1),'★' if min(o)>0 and seg['全']>=.7 and v>0 and p>=95 and sum(seg[t]>0 for t in seg if t!='全')>=4 else '通過なし');print('終了')
