"""12巡目: 流れが出ていない時期にロットを落とす。使い方: r12.py r10"""
import numpy as np,pandas as pd,port9,acct11 as a
if __name__=='__main__':
    Z=port9.load();K,R,W=a.build(Z);sh=port9.sh;S=port9.SEG;X=pd.DataFrame(R,index=a.ix,columns=K).groupby(level=0).sum()[:'2026-11-30'];X=X[X.index.weekday<5];pk=[k for k in K if all(sh(X[k][p:q])>0 for p,q in(S['選1'],S['選2']))];sd=a.SELD(X).std();u=np.array([1/sd[k] if k in pk else 0. for k in K])
    base=a.day(R,W,u);d=port9.M.groupby('day').agg(h=('hi','max'),l=('lo','min'),c=('p','last'));c=d.c;tr=np.maximum(d.h,c.shift())-np.minimum(d.l,c.shift());er=c.diff(60).abs()/c.diff().abs().rolling(60).sum();at=tr.rolling(20).mean()/c
    # セッションの日 D は UTC の D 日22時頃に終わる。UTC の日 D+1 から使う
    med=lambda s:(s>=s.rolling(250,min_periods=120).median()).where(s.rolling(250,min_periods=120).count()>=120)
    own=base.r[base.index.weekday<5].rolling(60).sum();F={'なし':None,'無駄のなさ':med(er),'組の成績':(own>0).where(own.notna()),'値幅':med(at)}
    F={k:(v if v is None else v.set_axis(v.index.astype(base.index.dtype))) for k,v in F.items()}
    def apply(f,k=0):
        if f is None: return base
        g=f.astype(float);g=pd.merge_asof(pd.DataFrame({'t':base.index}),g.shift(k).dropna().rename('g').reset_index().set_axis(['t','g'],axis=1),on='t',allow_exact_matches=False).g.values;m=np.where(g==1,1.,.25)   # 判定できない日(履歴不足)は4分の1
        return base.mul(m,axis=0)
    seg=lambda D:{s:round(sh(D.r[D.index.weekday<5][p:q]),2) for s,(p,q) in S.items()}
    for n,f in F.items():
        D=apply(f);v=a.SELD(D.r).pipe(lambda y:y[y.index.weekday<5]).std()*252**.5;print('==',n,seg(D),'有効な日の割合',None if f is None else round((f['2023':]==1).mean(),2))
        if f is not None:
            s=lambda D:sh(a.SELD(D.r[D.index.weekday<5]));N=np.array([s(apply(f,20*j)) for j in range(1,21)]);A=np.array([seg(apply(f,20*j))['全'] for j in range(1,21)]);print('   選ぶ区間の順位',(N<s(D)).mean(),'全期間の順位',(A<seg(D)['全']).mean())
        T=[]
        for t in(10,12,15,20):
            E=D*(t/v)
            for mode in(0,1): T.append(dict(揺れ=t,ロット='余裕' if mode else '一定',**a.many(E,mode,1),**a.boot(E,mode,1,2000)))
        print(pd.DataFrame(T).to_string())
