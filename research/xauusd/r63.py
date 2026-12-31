"""63巡目: 2015〜2021年で選び、2023〜2026年で確かめる(時刻×長さ×向き8つ)。決めごとは TICK_RESULTS.md"""
import os,glob,numpy as np,pandas as pd,r60,r59,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import load,rates,SEG
def first(f):
    z=np.load(f);t=z['t'].astype('int64')//g.FIVE;i=np.flatnonzero(np.r_[True,t[1:]!=t[:-1]]);return pd.DataFrame(dict(k=t[i],ao=z['a'][i].astype(float),b0=z['b'][i].astype(float)))
def opens(which,F):
    """5分足ごとの最初の気配。戻り: 中値、片道の実際の広がり"""
    if which=='now':
        with ProcessPoolExecutor(4) as P: X=pd.concat(P.map(first,g.FILES))
        X=X.drop_duplicates('k').set_index('k').reindex(F.k.values);assert (X.b0.values==F.bo.values).all();a=X.ao.values
    else: a=F.ao.values.astype(float)
    b=F.bo.values.astype(float);assert np.isfinite(a).all() and (a>=b).all();return (a+b)/2,(a-b)/2
HOLD=(2,6,12,24,46);NM=('買い','売り','同じ長さに続く','同じ長さに戻す','24時間に続く','24時間に戻す','5日に続く','5日に戻す')
def table(which,dff,cost,fixed,real=False):
    """行=営業日、列=(考え方,時刻,長さ)。値=費用と金利を引いた損益÷20日の値幅。建てない日は0"""
    F,ms,w,st=load(which);N=r60.width(F);MD,HF=opens(which,F);HF=HF*real;q=g.ny(ms);d=q.normalize();k=q.hour.values*2+q.minute.values//30;on=q.minute.values%30==0;X=pd.DataFrame(dict(d=d[on],k=k[on],o=MD[on],h=HF[on],st=st[on],N=N[on]))
    days=pd.date_range(d.min(),d.max(),freq='D');grid=lambda c:X.pivot(index='d',columns='k',values=c).reindex(index=days,columns=range(48)).values.ravel().astype(float)
    P,S,W=grid('o'),grid('st'),grid('N');n=len(P);cl=np.arange(n)
    HS=grid('h');Pf=pd.Series(P).bfill(limit=100).values;Hf=pd.Series(HS).bfill(limit=100).values                                      # 休場中に閉じる時刻が来たら、再開後の最初の値で閉じる
    r=dff.reindex(days).values.repeat(48)/36500;T=np.arange(n)%48;wd=days.dayofweek.values.repeat(48);night=np.where(T==34,np.where(wd==2,3.,np.where(wd<5,1.,0.)),0.);R_=np.r_[0,np.cumsum(night*np.nan_to_num(r))]
    past=pd.Series(P).ffill(limit=100).values;lag=lambda L:np.r_[np.full(L,np.nan),past[:-L]];out={}
    for h in HOLD:
        ex=np.r_[Pf[h:],np.full(h,np.nan)];mv=ex-P;fin=np.r_[(R_[1+h:]-R_[1:-h])[:n-h],np.full(h,np.nan)]*P;c=(cost if fixed else cost*W)+HS+np.r_[Hf[h:],np.full(h,np.nan)]
        sg=[np.ones(n),-np.ones(n)]
        for L in(h,48,7*48): s=np.sign(P-lag(L));sg+=[s,-s]
        for a,s in enumerate(sg):
            y=(s*mv-c*(s!=0)-np.where(s>0,fin,0))/W;y=np.where((S==0)&np.isfinite(y),y,0.).reshape(-1,48)
            for t in range(48): out[a,t,h]=y[:,t]
    Y=pd.DataFrame(out,index=days);return Y[Y.index.dayofweek<5]
sh=lambda Y:Y.mean()/Y.std()*252**.5
if __name__=='__main__':
    dff=rates();A=table('old',dff,.0106,False);a,b=A['2015-04-01':'2018-06-30'],A['2018-07-01':'2021-06-30'];s=np.minimum(sh(a),sh(b));n=(A!=0).sum();s[n<300]=np.nan
    print('通り',len(s),'両方プラス',int((s>0).sum()),'建てた日の中央',n.median());top=s.sort_values(ascending=False).index[:20]
    B=table('now',dff,400.,True)['2023-01-31':'2026-11-30'];B0=table('now',dff,0.,True)['2023-01-31':'2026-11-30'];Q1=table('now',dff,100.,True,True)['2023-01-31':'2026-11-30'];Q2=table('22',dff,100.,True,True)['2021-10-01':'2022-12-31'];Q3=table('old',dff,100.,True,True)['2015-04-01':'2021-06-30'];V=table('22',dff,400.,True)['2021-10-01':'2022-12-31'];f=lambda y:round(float(sh(y)),2)
    for x in top: print(NM[x[0]],f'{x[1]//2:02d}:{x[1]%2*30:02d}',f'{x[2]/2:.0f}時間','選ぶ',round(s[x],2),'2023-26',f(B[x]),'費用0',f(B0[x]),'21-22',f(V[x]),'| 実際の気配 15-21',f(Q3[x]),'21-22',f(Q2[x]),'23-26',f(Q1[x]))
    y=B[list(top)].mean(axis=1);seg={k:f(y[p:str((pd.Timestamp(q)-pd.Timedelta('1D')).date())]) for k,p,q in SEG};v=f(V[list(top)].mean(axis=1))
    rng=np.random.default_rng(63);z=np.array([sh(B[[(x[0],int(rng.integers(48)),x[2]) for x in top]].mean(axis=1)) for _ in range(1000)]);p=float((z<seg['全']).mean()*100)
    allr=pd.concat([s,sh(B)],axis=1).dropna();print('上位20の平均',seg,'費用0',f(B0[list(top)].mean(axis=1)),'21-22',v,'無作為の時刻 中央',round(float(np.median(z)),2),'順位',round(p,1));print('上位1割の2023-26の中央',round(float(allr[allr[0]>=allr[0].quantile(.9)][1].median()),2),'全体の中央',round(float(allr[1].median()),2))
    yr=Q1[list(top)].mean(axis=1);print('上位20の平均 実際の気配 23-26',f(yr),'21-22',f(Q2[list(top)].mean(axis=1)),'15-21',f(Q3[list(top)].mean(axis=1)));print('★' if seg['全']>=1 and sum(seg[k]>0 for k in seg if k!='全')>=4 and p>=95 and v>0 else '通過なし');print('終了')
