"""T011 30分ごとの判断を学習で決める(四半期ごとに過去だけで学習し、次の四半期で売買)。引数=モデル 種。比較=日付を入れ替えた学習。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from map_tod import *
from fund import dirs
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as HG
md=sys.argv[1] if (sys:=__import__('sys')) else 0;sh=lambda x:x.mean()/x.std()*252**.5 if x.std()>0 else 0
Hh=dirs(D,A);fd=np.array([np.nan_to_num(np.sign(Hh[1,k].reindex(days).values)) for k in'長中短']).T;C=[];Yy=[];T_s=taus[:-2]
nmz=sorted({k[1] for k in P});Xs=[];Ys=[]
for T_ in T_s:
    a=np.array([P.get((T_,k),np.full(n,np.nan)) for k in nmz]).T;Xs.append(np.c_[np.nan_to_num(a),fd,np.nan_to_num(P_['前日',])]);Ys.append((G[:,ix[min(T_+120,1410)]]-ent[:,ix[T_]])/atr)
XA=np.array(Xs);YA=np.nan_to_num(np.array(Ys));nT=len(T_s);tgx=np.array([ent[:,ix[x]] for x in T_s]+[G[:,ix[1410]]]).T
def run(perm=None):
    PR=np.zeros((nT,n));Yt=YA if perm is None else YA[:,perm]
    for s in pd.date_range('2024-01-01','2025-10-01',freq='QS'):
        tr=np.flatnonzero(days<s-pd.Timedelta('1D'));te=np.flatnonzero((days>=s)&(days<s+pd.offsets.QuarterBegin(startingMonth=1)))
        if md=='ridge':   # 時刻ごとの式を、全時刻共通の式へ縮める
            f=lambda idx:np.concatenate([XA[i][idx] for i in range(nT)]);sd=.3;m0=Ridge(alpha=3000).fit(f(tr),np.concatenate([Yt[i][tr] for i in range(nT)]))
            for i in range(nT): b_=m0.predict(XA[i][tr]);m1=Ridge(alpha=1500).fit(XA[i][tr],Yt[i][tr]-b_);PR[i,te]=m0.predict(XA[i][te])+m1.predict(XA[i][te])
        else:
            g_=lambda idx:np.concatenate([np.c_[XA[i][idx],np.full(len(idx),T_s[i])] for i in range(nT)]);h=HG(max_iter=60,learning_rate=.05,max_leaf_nodes=8,min_samples_leaf=400,l2_regularization=100,random_state=0).fit(g_(tr),np.concatenate([Yt[i][tr] for i in range(nT)]))
            for i in range(nT): PR[i,te]=h.predict(np.c_[XA[i][te],np.full(len(te),T_s[i])])
    return PR
def ev(PR,k):
    o=[];z=PR.T;c=.4/atr[:,None];w=np.where(np.abs(z)>k*c,z,0.)   # 予想がコストのk倍を超える時だけ
    pos=np.zeros((n,nT))
    for i in range(nT): pos[:,i:min(i+4,nT)]+=w[:,i:i+1]/4
    pos/=atr[:,None];dp=np.nan_to_num(np.diff(tgx,axis=1));q=np.c_[np.zeros(n),pos,np.zeros(n)];r=(pos*dp).sum(1);net=r-np.abs(np.diff(q,axis=1)).sum(1)*.2
    return [(sh(r[yr==y]),sh(net[yr==y])) for y in(2024,2025)]
PR=run()
for k in(0,.5,1.): v=ev(PR,k);print(md,f'予想>コスト×{k}',' '.join(f'{y}: 前{a:+.2f} 後{b_:+.2f}' for y,(a,b_) in zip((2024,2025),v)))
r=np.random.default_rng(0);Z=[]
for _ in range(20 if md=='ridge' else 6):
    p=np.arange(n)
    for y in(2023,2024,2025): k=np.flatnonzero(yr==y);p[k]=r.permutation(k)
    Z.append(np.array(ev(run(p),0))[:,0])
print(' 日付を入れ替えた学習のコスト前シャープ 中央',np.median(Z,0).round(2),'最大',np.max(Z,0).round(2))
