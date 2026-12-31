"""T022 箱の仮想の建玉(4〜7巡目の1時間足278本)の状態。足の確定時点で分かる値だけ(XAU_TF=60)。"""
import pickle
from feat4 import *
from box2 import ev
def trades8(b,G):
    """取引ごとに 売買・入り1分・出1分・入り値・損切り価格・R・決済種別。入り値は損切り価格と損切り幅から戻す。"""
    from logics4 import L4; from logics5 import L5; from logics6 import L6; from logics7 import L7
    from feat5 import feats5
    F=b.F;G={**G,**feats5(b.A,F)};rg=F['rng'];G['uws']=lambda k:rm(F['uw']*rg,k,'sum')/rm(rg,k,'sum');G['lws']=lambda k:rm(F['lw']*rg,k,'sum')/rm(rg,k,'sum');q=[]
    for fn,L_ in(('box4_tr.pkl',L4),('box5h_tr.pkl',L5),('box6h_tr.pkl',L6),('box7h_tr.pkl',L7)):
        R=pickle.load(open(S+fn,'rb'));assert len(R)==len(L_)
        for x,r in zip(L_,R):
            r=r[0] if isinstance(r,tuple) else r
            if not len(r): continue
            s=1. if x[0]=='B' else -1.;st=np.asarray(ev(x[6],G),float)[r[:,0].astype(int)];q.append(np.c_[np.full(len(r),s),r[:,1],r[:,2],st+s*r[:,4],st,r[:,3]/r[:,4],r[:,5]])
    return np.vstack(q)
NM='n u w g st nk ko kp k3 e3 t3 rr mx ag'.split()
def feats8(F,T,fake=0):
    """fake=k: 建玉の状態だけをk営業日ずらした別の日の同じ時刻のものに差し替える(値段は今の値段からの距離/ATRで移す)。"""
    i1=F['i1'];c,a=F['c'],F['a'];n=len(c);day=pd.DatetimeIndex(F['day']);dn=pd.factorize(F['day'])[0];i0d=pd.Series(F['i0']).groupby(dn).transform('first').values;X={}
    for z,s in(('B',1),('S',-1)):
        t=T[T[:,0]==s];en,ex,px,st,R,why=t[:,1],t[:,2],t[:,3],t[:,4],t[:,5],t[:,6];o={k:np.full(n,np.nan) for k in NM};oe=np.argsort(en);en,ex,px,st,R,why=[q[oe] for q in(en,ex,px,st,R,why)];M=0;pd_=-1
        for b in range(n):
            j=i1[b];d0=i0d[b];lo=np.searchsorted(en,d0);hi=np.searchsorted(en,j,side='right');k=slice(lo,hi);op=ex[k]>j;m=int(op.sum())   # 日をまたがないので当日分だけ見る
            if dn[b]!=pd_: M=0;pd_=dn[b]
            M=max(M,m);dead=~op;kk=dead&(why[k]==1);tk=dead&(R[k]>0)&(why[k]!=1);j3=i1[max(b-3,0)]
            o['n'][b]=m;o['nk'][b]=kk.sum();o['k3'][b]=(kk&(ex[k]>j3)).sum();o['e3'][b]=(en[k]>j3).sum();o['t3'][b]=(tk&(ex[k]>j3)).sum();o['rr'][b]=R[k][dead].sum();o['mx'][b]=M
            if m: p=px[k][op];o['u'][b]=p.mean();o['w'][b]=(s*(c[b]-p)>0).mean();o['g'][b]=s*(c[b]-p.mean())/a[b];o['st'][b]=np.median(st[k][op]);o['ag'][b]=(j-en[k][op]).mean()/60
            if kk.any(): o['ko'][b]=st[k][kk].mean();o['kp'][b]=(st[k][kk].max() if s<0 else st[k][kk].min())
        for q in NM: X[q+z]=o[q]
    if fake:
        m_=F['m']
        def alt(x):
            q=pd.DataFrame(dict(d=day.values,m=m_,x=x)).pivot(index='d',columns='m',values='x');q=pd.DataFrame(np.roll(q.values,fake,axis=0),q.index,q.columns);return q.stack(future_stack=True).reindex(pd.MultiIndex.from_arrays([day.values,m_])).values
        for q in X: X[q]=c+alt((X[q]-c)/a)*a if q[:-1] in('u','st','ko','kp') else alt(X[q])
    D=pd.DataFrame({k:v for k,v in X.items()}).groupby(day.values).last();s=lambda x,i=1:pd.Series(x).shift(i).reindex(day.values).values.astype(float)
    for z in 'BS':
        X['a'+z]=s(D['mx'+z].rolling(20).mean());X['q'+z]=X['n'+z]/X['a'+z]   # 普段(20日)の最大の本数に対する混み具合
        X['y'+z]=s(D['rr'+z]);X['y5'+z]=s(D['rr'+z].rolling(5).sum());X['yk'+z]=s(D['nk'+z]);X['ym'+z]=s(D['mx'+z]);X['yo'+z]=s(D['ko'+z]);X['ak'+z]=s(D['nk'+z].rolling(20).mean())
        L=pd.DataFrame(dict(d=day.values,u=X['u'+z])).groupby('d').u.last();X['yu'+z]=s(L)   # 前日、引け近くまで残った建玉の平均の入り値
        l=D['rr'+z]<0;X['ls'+z]=s(l.astype(int).groupby((~l).cumsum()).cumsum())   # 負けの日が続いた数
    return X
if __name__=='__main__':
    import warnings;warnings.filterwarnings('ignore')
    from box7 import G7
    b,G=G7();T=trades8(b,G);np.save(S+'tr8.npy',T);F=b.F;X=feats8(F,T);bad={}
    # 入り値の検算: 成行の取引は始値+0.35/-0.05
    o_=b.A.o[T[:,1].astype(int)];print('取引',len(T),'成行の入り値と一致',round(float(np.isclose(T[:,3],o_+np.where(T[:,0]>0,.35,-.05),atol=1e-6).mean()),3))
    # 先読み検査: 途中の時点までに決済した取引と、まだ決済していない取引(決済時刻と結果を消す)だけで同じ値になるか
    for e in('2024-03-13 15:59','2025-06-19 11:59'):
        z=np.flatnonzero(pd.DatetimeIndex(F['t'])<=pd.Timestamp(e))[-1]+1;Fb={k:(v[:z] if hasattr(v,'__len__') and len(v)==len(F['c']) else v) for k,v in F.items()};j=F['i1'][z-1];t=T[T[:,1]<=j].copy();q=t[:,2]>j;t[q,2]=1e12;t[q,5]=99;t[q,6]=0;Xb=feats8(Fb,t)
        for k in Xb:
            x,y=X[k][:z],Xb[k];w=~(np.isclose(x,y,atol=1e-6)|(np.isnan(x)&np.isnan(y)))
            if w.any(): bad[k,e]=int(w.sum())
    print('状態量',len(X),'不一致',bad);k=pd.DatetimeIndex(F['t'])>='2023-03-01';m=F['m']
    for h in(480,720,960,1200):
        w=k&(m==h);print('■',h//60,'時');[print(nm,f'欠{np.isnan(x[w]).mean()*100:.0f}%',np.nanpercentile(x[w],[10,50,90]).round(2) if nm[:-1] not in('u','st','ko','kp','yo','yu') else np.nanpercentile(((F['c']-x)/F['a'])[w],[10,50,90]).round(2),end=' | ') for nm,x in X.items()];print()
