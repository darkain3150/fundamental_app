"""T023 静かで進まない日々の状態量(逆算で、マイナス月が連続する所に共通していた形)。前日までの「いつもの」伸び・外し幅・値幅の使い方と、当日のそれとの差。XAU_TF=60。"""
from feat4 import *
def feats9(A,F,G,fake=0):
    """fake=k: 前日までの「いつもの」値(割合)だけをk営業日ずらした別の日のものに差し替える(比較用)。前日・当日の値段は実際のまま。"""
    o,h,l,c,a,da,do,m=[F[k] for k in('o','h','l','c','a','da','do','m')];day=pd.DatetimeIndex(F['day']);D=A.D;X={}
    def s(x,i=1,f=0):
        y=pd.Series(np.asarray(x,float),D.index).shift(i)
        if f and fake: k=D.index>='2022-12-01';y=y.copy();y.loc[k]=np.roll(y[k].values,fake)
        return np.asarray(y.reindex(day).values,float)
    R=D.h-D.l;at=D.atr;pc=D.c.shift();gd=lambda x:pd.Series(np.asarray(x,float)).groupby(day.values)
    X['qd']=s(R.rolling(10).mean()/R.rolling(60).mean(),f=1);X['nt']=s((D.c-D.c.shift(20))/(at*20**.5),f=1);d1=np.sign(D.c-pc);X['rv10']=s(((d1*d1.shift())<0).astype(int).rolling(10).mean(),f=1)
    # いつもの伸び(始値から上・下)と、前日高値・安値を超えた日の「外し幅」
    mu=((D.h-D.o)/at).rolling(10).median();md=((D.o-D.l)/at).rolling(10).median();X['mu'],X['md']=s(mu,f=1),s(md,f=1);X['Lu'],X['Ld']=do+X['mu']*da,do-X['md']*da
    ovh=((D.h-D.h.shift())/at).where(D.h>D.h.shift());ovl=((D.l.shift()-D.l)/at).where(D.l<D.l.shift());X['xo'],X['xu']=s(ovh.rolling(20,min_periods=4).median(),f=1),s(ovl.rolling(20,min_periods=4).median(),f=1)
    X['nfo']=s(((D.h>D.h.shift())&(D.c<D.h.shift())).astype(int).rolling(10).sum(),f=1);X['nfu']=s(((D.l<D.l.shift())&(D.c>D.l.shift())).astype(int).rolling(10).sum(),f=1);X['crt']=s(((D.c-D.l)/R).rolling(10).mean(),f=1)
    X['cl5']=s((D.c.rolling(5).max()-D.c.rolling(5).min())/at,f=1);X['cm5']=s((D.c.rolling(5).max()+D.c.rolling(5).min())/2);X['ndr']=s((R<at).astype(int).groupby((R>=at).cumsum()).cumsum(),f=1)
    # 当日: 値幅の使い方が、いつもの同じ時刻と比べてどうか
    dH,dL=G['dH'],G['dL'];us=(dH-dL)/da;t_=pd.Series(us).groupby(m).transform(lambda x:x.shift().rolling(20,min_periods=10).mean()).values
    if fake: q=pd.DataFrame(dict(d=day.values,m=m,x=t_)).pivot(index='d',columns='m',values='x');q=pd.DataFrame(np.roll(q.values,fake,axis=0),q.index,q.columns);t_=q.stack(future_stack=True).reindex(pd.MultiIndex.from_arrays([day.values,m])).values
    X['ur']=us/t_;X['dmd']=(dH+dL)/2;X['pdm']=(F['ph']+F['pl'])/2;dc=np.abs(np.r_[np.nan,np.diff(c)]);X['ed']=np.abs(c-do)/np.maximum(gd(np.nan_to_num(dc)).cumsum().values,.01)
    sg=c>do;X['xdo']=gd(((sg!=(np.nan_to_num(P(sg))>0))&(F['nb']>0)).astype(float)).cumsum().values
    y=pd.Series(c).groupby(m);X['ys'],X['sl5']=y.shift().values,y.transform(lambda x:x.shift().rolling(5).mean()).values;X['bm']=gd(F['rng']).cummax().values/a
    q_=(F['rng']<.6*a);X['nq']=pd.Series(q_.astype(int)).groupby((~pd.Series(q_)).cumsum()).cumsum().values.astype(float)
    # 当日、前日高値・安値を超えてから戻った回数
    f=lambda b:gd(np.asarray(b,float)).cumsum().values;X['fh'],X['fl_']=f((h>F['ph'])&(c<F['ph'])),f((l<F['pl'])&(c>F['pl']))
    assert not [k for k in X if k in G],[k for k in X if k in G];return X
if __name__=='__main__':
    def g(e): A=Data(e);F=feats(A);return F,feats9(A,F,{**F,**feats4(A,F)})
    Fa,Xa=g('2025-12-31 23:59');bad={}
    for e in('2024-03-13 15:59','2025-06-19 11:59'):
        Fb,Xb=g(e);n=len(Fb['c'])
        for k in Xb:
            x,y=np.asarray(Xa[k],float)[:n],np.asarray(Xb[k],float);w=~(np.isclose(x,y,atol=1e-6,rtol=1e-9)|(np.isnan(x)&np.isnan(y)))
            if w.any(): bad[k,e]=(int(w.sum()),str(Fa['t'][np.flatnonzero(w)[0]]))
    print('先読み検査: 状態量',len(Xa),'不一致',bad);k=pd.DatetimeIndex(Fa['t'])>='2023-02-01'
    for nm,x in Xa.items(): y=np.asarray(x,float)[k];print(nm,f'欠{np.isnan(y).mean()*100:.0f}%',np.nanpercentile(y,[10,50,90]).round(2),end=' | ')
