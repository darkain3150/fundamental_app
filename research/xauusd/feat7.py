"""T021 もみ合いの箱、日足・週足の形、円建ての金、金銀比。確定した足・確定した前日だけ(XAU_TF=60)。"""
from feat4 import *
def feats7(A,F,G,fake=0):
    """fake=k: 銀・ドル円の値をk営業日ずらした別の日の同じ時刻の値に差し替える(比較用)。金の値は実際のまま。"""
    o,h,l,c,v,a,da=[F[k] for k in('o','h','l','c','v','a','da')];day=pd.DatetimeIndex(F['day']);D=A.D;X={};n=len(c);m=F['m']
    s=lambda x,i=1:np.asarray(pd.Series(x).reindex(D.index).shift(i).reindex(day).values,float);R=D.h-D.l
    # もみ合いの箱: 前日までの10日の高安。端の近くまで来た日の数、外へ出て中で終わった日の数
    H10,L10=D.h.rolling(10).max(),D.l.rolling(10).min();X['rg']=(F['d10e']<.35).astype(float);X['bxh'],X['bxl']=s(H10),s(L10);X['bxm']=(X['bxh']+X['bxl'])/2;X['bxw']=(X['bxh']-X['bxl'])/da;X['bxp']=(c-X['bxl'])/(X['bxh']-X['bxl'])
    X['ntu']=s(sum((D.h.shift(i)>H10-.35*D.atr).astype(int) for i in range(10)));X['ntl']=s(sum((D.l.shift(i)<L10+.35*D.atr).astype(int) for i in range(10)))
    X['fbu']=s(((D.h>H10.shift())&(D.c<H10.shift())).astype(int).rolling(10).sum());X['fbl']=s(((D.l<L10.shift())&(D.c>L10.shift())).astype(int).rolling(10).sum())
    X['dov']=s(((np.minimum(D.h,D.h.shift())-np.maximum(D.l,D.l.shift()))/R).rolling(5).mean());X['ud10']=s((D.c>D.o).astype(int).rolling(10).sum());X['djr']=s((D.c-D.o).abs()/R);X['c3']=s((D.c-D.c.shift(3))/D.atr)
    m5=D.c.rolling(5).mean();x=np.sign(D.c-m5);X['xm5']=s((x!=x.shift()).astype(int).rolling(8).sum())
    f=lambda q:pd.Series(q).rolling(20).apply(np.argmax,raw=True);X['dhi'],X['dlo']=s(19-f(D.h)),s(19-f(-D.l))   # 20日高値・安値からの日数
    # 日足の山と谷(左右2日で確定)
    w=swings(D.h.values,D.l.values,2);X['zh1'],X['zh2'],X['zl1'],X['zl2']=[s(pd.Series(q,D.index)) for q in w]
    # 10日で一番大きな日
    b=(D.c-D.o)/D.atr;ix=b.abs().rolling(10).apply(np.argmax,raw=True);ii=np.arange(len(D))-9+ix.values;ok=ii==ii;j=np.where(ok,ii,0).astype(int);g=lambda y:s(pd.Series(np.where(ok,np.asarray(y,float)[j],np.nan),D.index));X['bgh'],X['bgl'],X['bgb'],X['bgn']=g(D.h),g(D.l),g(b),s(pd.Series(9-ix.values,D.index))
    # 週足: 前の週・その前の週
    wk=D.index-pd.to_timedelta(D.index.dayofweek,unit='D');W=D.groupby(wk).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'));k=day-pd.to_timedelta(day.dayofweek,unit='D');aw=lambda y,i=1:y.shift(i).reindex(k).values.astype(float)
    X['w2h'],X['w2l'],X['w2c']=aw(W.h,2),aw(W.l,2),aw(W.c,2);X['wcl']=aw((W.c-W.l)/(W.h-W.l));X['wbd']=aw((W.c-W.o)/(W.h-W.l));X['wrg']=aw((W.h-W.l)/(W.h-W.l).rolling(6).mean());X['w3m']=aw((W.h.rolling(3).max()+W.l.rolling(3).min())/2)
    # 円建ての金と金銀比
    def alt(x):
        if not fake: return x
        q=pd.DataFrame(dict(d=day.values,m=m,x=x)).pivot(index='d',columns='m',values='x');q=pd.DataFrame(np.roll(q.values,fake,axis=0),q.index,q.columns);return q.stack(future_stack=True).reindex(pd.MultiIndex.from_arrays([day.values,m])).values
    jp,ag=alt(F['jp']),alt(F['ag']);gd=lambda y:pd.Series(np.asarray(y,float)).groupby(day.values)
    for nm,y in(('xj',c*jp),('gs',c/ag),('sv',ag),('uj',jp)):
        X[nm]=y;dc=gd(y).last();dc.index=pd.DatetimeIndex(dc.index);dx,di=gd(y).max(),gd(y).min();dx.index=di.index=dc.index;z=lambda q,i=1:q.shift(i).reindex(day).values.astype(float);X[nm+'c'],X[nm+'h'],X[nm+'l']=z(dc),z(dx),z(di)
        X[nm+'H'],X[nm+'L'],X[nm+'5']=z(dx.rolling(20).max()),z(di.rolling(20).min()),z(dc.rolling(5).mean());X[nm+'a']=z(dc.diff().abs().rolling(20).mean());X[nm+'p']=(y-X[nm+'L'])/(X[nm+'H']-X[nm+'L']);X[nm+'d']=(y-X[nm+'c'])/X[nm+'a'];X[nm+'k']=z((dc-dc.shift(5)))/X[nm+'a']
        X[nm+'x']=gd(y).cummax().values;X[nm+'n']=gd(y).cummin().values
    X['gd']=(c-F['pc'])/s(D.c.diff().abs().rolling(20).mean())   # 金の当日の動き(普段の1日の動きに対する割合)
    bad=[q for q in X if q in G];assert not bad,bad
    return X
if __name__=='__main__':
    import warnings;warnings.filterwarnings('ignore')
    def g(e): A=Data(e);F=feats(A);return F,feats7(A,F,{**F,**feats4(A,F)})
    Fa,Xa=g('2025-12-31 23:59');bad={}
    for e in('2024-03-13 15:59','2025-06-19 11:59'):
        Fb,Xb=g(e);n=len(Fb['c'])
        for k in Xb:
            x,y=np.asarray(Xa[k],float)[:n],np.asarray(Xb[k],float);w=~(np.isclose(x,y,atol=1e-6,rtol=1e-9)|(np.isnan(x)&np.isnan(y)))
            if w.any(): bad[k,e]=(int(w.sum()),str(Fa['t'][np.flatnonzero(w)[0]]))
    print('状態量',len(Xa),'不一致',bad);k=pd.DatetimeIndex(Fa['t'])>='2023-02-01'
    for nm,x in Xa.items(): y=np.asarray(x,float)[k];print(nm,f'欠{np.isnan(y).mean()*100:.0f}%',np.nanpercentile(y,[10,50,90]).round(2),end=' | ')
