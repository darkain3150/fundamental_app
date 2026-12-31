"""67巡目: 場面で分けた時刻の形。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,r60,rb_sig as g
from r61 import load,rates,SEG
from r63 import opens,HOLD,sh
NM=[a+b for b in('・上げの中','・下げの中','・荒い','・静か') for a in('買い','売り')]
def table(which,dff,cost,fixed,real=False):
    F,ms,w,st=load(which);N=r60.width(F);MD,HF=opens(which,F);HF=HF*real;q=g.ny(ms);d=q.normalize();k=q.hour.values*2+q.minute.values//30;on=q.minute.values%30==0;X=pd.DataFrame(dict(d=d[on],k=k[on],o=MD[on],h=HF[on],st=st[on],N=N[on]))
    days=pd.date_range(d.min(),d.max(),freq='D');grid=lambda c:X.pivot(index='d',columns='k',values=c).reindex(index=days,columns=range(48)).values.ravel().astype(float)
    P,S,W,HS=[grid(c) for c in('o','st','N','h')];n=len(P);Pf,Hf=[pd.Series(x).bfill(limit=100).values for x in(P,HS)];r=dff.reindex(days).values.repeat(48)/36500;T=np.arange(n)%48;wd=days.dayofweek.values.repeat(48);R_=np.r_[0,np.cumsum(np.where(T==34,np.where(wd==2,3.,np.where(wd<5,1.,0.)),0.)*np.nan_to_num(r))]
    past=pd.Series(P).ffill(limit=100).shift().values;up=np.sign(past-np.r_[np.full(28*48,np.nan),past[:-28*48]])
    nd=pd.Series(N).groupby(np.asarray((q+pd.Timedelta('6h59min')).normalize())).first();md=nd.rolling(120).median();vv=pd.Series(np.sign(nd-md).values,index=nd.index);vo=vv.reindex((days.values.repeat(48)+T*np.timedelta64(30,'m')+np.timedelta64(419,'m')).astype('datetime64[D]')).values   # 値幅は前日までの20日(r60.width)
    out={}
    for h in HOLD:
        ex=np.r_[Pf[h:],np.full(h,np.nan)];mv=ex-P;fin=np.r_[(R_[1+h:]-R_[1:-h])[:n-h],np.full(h,np.nan)]*P;c=(cost if fixed else cost*W)+HS+np.r_[Hf[h:],np.full(h,np.nan)]
        for a in range(8):
            s=(1. if a%2==0 else -1.)*((up,-up,vo,-vo)[a//2]>0);y=(s*mv-c*(s!=0)-np.where(s>0,fin,0))/W;y=np.where((S==0)&np.isfinite(y),y,0.).reshape(-1,48)
            for t in range(48): out[a,t,h]=y[:,t]
    Y=pd.DataFrame(out,index=days);return Y[Y.index.dayofweek<5]
if __name__=='__main__':
    dff=rates();A=table('old',dff,.0106,False);a,b=A['2015-04-01':'2018-06-30'],A['2018-07-01':'2021-06-30'];s=np.minimum(sh(a),sh(b));n=(A!=0).sum();s[n<200]=np.nan;top=[]
    for x in s.sort_values(ascending=False).index:
        if all(x[0]!=y[0] or x[2]!=y[2] or min((x[1]-y[1])%48,(y[1]-x[1])%48)>4 for y in top): top.append(x)
        if len(top)==20: break
    print('通り',len(s),'両方プラス',int((s>0).sum()),'建てた日の中央',n.median())
    B=table('now',dff,400.,True)['2023-01-31':'2026-11-30'];V=table('22',dff,400.,True)['2021-10-01':'2022-12-31'];Q=table('now',dff,100.,True,True)['2023-01-31':'2026-11-30'];f=lambda y:round(float(sh(y)),2)
    for x in top: print(NM[x[0]],f'{x[1]//2:02d}:{x[1]%2*30:02d}',f'{x[2]/2:.0f}時間','選ぶ',round(s[x],2),'回数',n[x],'2023-26',f(B[x]),'21-22',f(V[x]))
    y=B[top].mean(axis=1);seg={k:f(y[p:str((pd.Timestamp(q)-pd.Timedelta('1D')).date())]) for k,p,q in SEG};v=f(V[top].mean(axis=1));m=int(sys.argv[1]) if len(sys.argv)>1 else 1000
    rng=np.random.default_rng(67);z=np.array([sh(B[[(x[0],int(rng.integers(48)),x[2]) for x in top]].mean(axis=1)) for _ in range(m)]);p=float((z<seg['全']).mean()*100);al=pd.concat([s,sh(B)],axis=1).dropna()
    F,ms,w0,st=load('now');y0=r60.daily(r60.run(w0.astype(float),*[F[c].values.astype(float) for c in('bo','bc')],st,np.full(len(F),200.),np.zeros(len(F))),ms);y0.index=pd.DatetimeIndex(y0.index).tz_localize(None);J=y.to_frame('a').join(y0.rename('b'),how='inner');co=float(J.corr().iloc[0,1])
    print('考え方ごとの中央',{NM[i]:round(float(al[1][[k for k in al.index if k[0]==i]].median()),2) for i in range(8)},'順位相関',round(float(al[0].rank().corr(al[1].rank())),2));print('上位20の平均',seg,'21-22',v,'実際の気配',f(Q[top].mean(axis=1)),'無作為の時刻 中央',round(float(np.median(z)),2),'順位',round(p,1),'今の組との相関',round(co,2))
    print('★' if seg['全']>=1 and sum(seg[k]>0 for k in seg if k!='全')>=4 and p>=95 and v>0 and co<=.4 else '通過なし');print('終了')
