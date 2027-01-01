"""171巡目の材料: 1分の値幅(時刻ごと)・トレンドフィルター・通貨の強弱。節目 ms より前に終わった分だけを使う。使い方: min1.py (結果は $XAU_WORK/mine/min1_A.npz・_B.npz) / min1.py look(途中で切った点検)"""
import os,sys,glob,numpy as np,pandas as pd
from numba import njit
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../loop',H+'/../../fx',H+'/..',H]
R=os.environ['XAU_WORK'].rstrip('/')+'/';TAG=dict(A=('old05/',range(2005,2015)),B=('old/',range(2015,2022)))
def one(a):
    """1分の中値の高安の幅。30分以上まったく動かない所は休場として除く(W085)"""
    o,y=a;r=lambda s:pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+o+f'x{y}?{s}.csv'))]).drop_duplicates('timestamp').set_index('timestamp').sort_index();b,a=r('b'),r('a');i=b.index.intersection(a.index);b,a=b.loc[i],a.loc[i]
    fl=((b.high==b.low)&(a.high==a.low)).values;c=np.cumsum(np.r_[True,fl[1:]!=fl[:-1]]);k=~(fl&(np.bincount(c)[c]>=30));return i.values[k]//60000,((b.high-b.low+a.high-a.low)/2).values[k]
def slots(s,cut=None):
    from concurrent.futures import ProcessPoolExecutor
    o,Y=TAG[s]
    with ProcessPoolExecutor(3) as P: Q=list(P.map(one,[(o,y) for y in Y]))
    t,r=np.concatenate([q[0] for q in Q]),np.concatenate([q[1] for q in Q])
    if cut is not None: k=t<cut//60000;t,r=t[k],r[k]
    g=pd.DataFrame(dict(k=t//30,r=r)).groupby('k').r.agg(['mean','max','sum','size']);return g[g['size']>=15]
JST,LON,NY=('Asia/Tokyo','Europe/London','America/New_York');EV=[(JST,h*60) for h in(10,14,16,21,1)]+[(LON,480),(LON,960),(NY,510),(NY,570)]
def minute(s,ms,cut=None):
    """戻り: 名前→節目ごとの値"""
    g=slots(s,cut);u=pd.to_datetime(g.index.values*1800000,unit='ms',utc=True);ny=u.tz_convert(NY);sl=ny.hour.values*2+ny.minute.values//30;v=pd.Series(g['mean'].values,index=g.index)
    nm=v.groupby(sl).transform(lambda x:x.shift().rolling(20,min_periods=10).mean());rat=v/nm;day=v.shift().rolling(920,min_periods=400).mean();kn=ms//1800000
    at=lambda z,k:pd.Series(z).reindex(k).values;o={}
    o['直前30分の値幅÷同じ時刻の普段']=at(rat,kn-1);o['直前4時間の比の平均']=at(rat.rolling(8,min_periods=4).mean(),kn-1);o['いちばん大きい1分の割合']=at(pd.Series((g['max']/g['sum']).values,index=g.index),kn-1)
    nx=pd.to_datetime(ms,unit='ms',utc=True).tz_convert(NY);ns=nx.hour.values*2+nx.minute.values//30;T=pd.DataFrame(dict(k=g.index.values,s=sl,m=v.groupby(sl).transform(lambda x:x.rolling(20,min_periods=10).mean()).values,d=v.rolling(920,min_periods=400).mean().values)).sort_values('k')
    Q=pd.DataFrame(dict(k=kn-1,s=ns,i=np.arange(len(ms)))).sort_values('k');a=pd.merge_asof(Q,T[['k','s','m']],on='k',by='s',tolerance=48*10).sort_values('i').m.values;d=pd.merge_asof(Q,T[['k','d']],on='k',tolerance=48*10).sort_values('i').d.values
    o['次の30分の普段÷1日の普段']=a/d;o['直前4時間の値幅÷1日の普段']=at(v.rolling(8,min_periods=4).mean(),kn-1)/d
    for z,m in EV:
        l=u.tz_convert(z);q=(l.hour.values*60+l.minute.values)==m;w=rat[q].dropna();i=np.searchsorted(w.index.values,kn-1,'right')-1;ok=(i>=0);ok[ok]&=(kn[ok]-w.index.values[i[ok]])<=48;x=np.full(len(ms),np.nan);x[ok]=w.values[i[ok]];o[f'{z.split("/")[1]} {m//60}:{m%60:02d} の比']=x
    return o
@njit(cache=True)
def tail(src,close,L,df,scl,mult):
    """Student-t の重みを付けた平均と反転の線。式は QuantAlgo「Student-t Adaptive Trend」(CC BY-NC-SA 4.0)の考え方を、自分で書き直したもの。判定は確定した足の終値"""
    n=len(src);st=np.zeros(n);zs=np.full(n,np.nan);di=np.full(n,np.nan);a=2/(L+1);b=2/(scl+1);lev=src[0];var=np.nan;cs=0.;cn=0;s=0;ln=np.nan
    for i in range(n):
        if i:
            if np.isnan(var):
                cs+=(src[i]-src[i-1])**2;cn+=1;lev+=a*(src[i]-lev)
                if cn==scl: var=cs/scl
            else:
                g=src[i]-lev;k=(df+1)/(df+(g*g/var if var>0 else 0.));lev+=min(a*k,1.)*g;var+=b*(k*g*g-var)
        if np.isnan(var): continue
        u=max(var**.5,abs(lev)*1e-6);up=lev+u*mult;lo=lev-u*mult
        if s==0: s=1 if close[i]>=lev else -1;ln=lo if s>0 else up
        elif s>0:
            ln=max(ln,lo)
            if close[i]<ln: s=-1;ln=up
        else:
            ln=min(ln,up)
            if close[i]>ln: s=1;ln=lo
        st[i]=s;zs[i]=(close[i]-lev)/u;di[i]=(close[i]-ln)/u
    return st,zs,di
PRE=dict(既定=(16,4.,50,1.6),速い=(10,5.,30,1.4),遅い=(30,3.,100,1.8))
def trend(x,b,N_,pre='既定'):
    """x: 節目の終値(対数)。足N_本ごとに、終わった足だけで判定する。高安は節目の値の最大・最小(1分の高安ではない近似)"""
    n=len(x);o=np.zeros((3,n))
    for g in np.unique(b):
        q=np.flatnonzero(b==g);m=len(q)//N_;X=np.log(x[q[:m*N_]].astype(float)).reshape(m,N_);c=X[:,-1];r=tail((X.max(1)+X.min(1)+c)/3,c,*PRE[pre]);e=q[np.arange(m)*N_+N_-1]
        for j in range(3): z=np.full(len(q),np.nan);z[e-q[0]]=r[j];o[j][q]=pd.Series(z).ffill().values
    return o
def strength(ms,b,x,cut=None):
    """通貨の強弱: 8通貨の、ほかの7通貨に対する平均の変化率を、過去250日の中の順位(0〜1)にする。金は8通貨に対する平均の変化率"""
    import addfx;X=addfx.closes(ms,cut);C=np.c_[np.zeros(len(ms)),X];lg=np.log(x.astype(float));o={}
    nm=['USD']+list(addfx.fx.CUR)
    for L,d in((46,'1日'),(230,'5日')):
        D=np.full_like(C,np.nan);D[L:]=C[L:]-C[:-L];g=np.full(len(ms),np.nan);g[L:]=lg[L:]-lg[:-L];bad=np.r_[np.ones(L,bool),b[L:]!=b[:-L]];D[bad]=np.nan;g[bad]=np.nan
        mean=D.mean(1,keepdims=True);V=np.c_[(D-mean)*8/7,g-mean[:,0]]
        P=pd.DataFrame(V).rolling(46*250,min_periods=46*60).rank(pct=True).values
        for j,c in enumerate(nm+['金']): o[f'{c}の強さ {d}']=P[:,j]
        o[f'通貨のばらけ方 {d}']=pd.Series(D.std(1)).rolling(46*250,min_periods=46*60).rank(pct=True).values
    return o
def build(s,ms,x,b,cut=None):
    F={'分':minute(s,ms,cut),'強弱':strength(ms,b,x,cut)};t={}
    for n,d in((1,'30分'),(4,'2時間'),(46,'1日')):
        a=trend(x,b,n)
        for v,k in zip(a,('向き','伸び','線までの距離')): t[f'流れの{k} {d}']=v
    F['流れ']=t;return F
if __name__=='__main__':
    from engine import W
    for s in 'AB':
        Z=np.load(W+s+'.npz');ms,x,b=Z['ms'],Z['x'],Z['b'];F=build(s,ms,x,b)
        if sys.argv[1:]==['look']:
            for q in(.37,.81):
                i=int(len(ms)*q);G=build(s,ms[:i],x[:i],b[:i],ms[i-1]);print(s,q,'食い違い',[k for g in F for k in F[g] if not np.allclose(F[g][k][:i],G[g][k],equal_nan=True,rtol=1e-9)],flush=True)
            print({k:(round(float(np.nanmedian(v)),3),round(float(np.isnan(v).mean()),3)) for g in F.values() for k,v in g.items()});continue
        np.savez(R+f'mine/min1_{s}.npz',**{g+'|'+k:v for g in F for k,v in F[g].items()});print(s,len(ms),'材料',sum(map(len,F.values())),flush=True)
