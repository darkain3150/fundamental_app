"""68巡目: 値段以外の日次データで、持つ時期を分ける。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,r60,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r61 import load,rates,SEG
from r66 import noon,pnl,sh
SR={'実質10年':('DFII10',3),'2年':('DGS2',3),'期待インフレ':('T10YIE',3),'VIX':('VIXCLS',3),'GVZ':('GVZCLS',3),'広義のドル':('DTWEXBGS',7),'原油':('DCOILWTICO',5)}
def sigs(D):
    S={}
    for nm,(f,lag) in SR.items():
        x=pd.read_csv(g.R+f'ext68/{f}.csv',index_col=0,parse_dates=True).iloc[:,0];x=pd.to_numeric(x,errors='coerce').dropna()
        for n in(5,20,60):
            c=np.sign(x-x.shift(n)).dropna();c.index=c.index+pd.offsets.BDay(lag);c=c[~c.index.duplicated(keep='last')];j=np.searchsorted(c.index.values,D.index.values,side='right')-1;old=(D.index.values-c.index.values[np.maximum(j,0)]).astype('timedelta64[D]').astype(int);v=np.where((j>=0)&(old<=10),c.values[np.maximum(j,0)],0.)   # 10日より古い値は判定なし
            for a,u in(('上がった',1),('下がった',-1)):
                for b,s in(('買い',1.),('売り',-1.)): S[nm,n,a,b]=s*(v==u)
    return S
W=lambda S,ks:sum(S[x] for x in ks)/len(ks)
def init(): global D_,S_,dff; dff=rates();D_=noon('now');S_=sigs(D_)
def one(a):
    kind,x,ks=a;w=W(S_,ks);w=np.r_[np.zeros(x),w[:len(w)-x]] if x else w;return sh(pnl(D_,w,dff,400.)['2023-01-31':'2026-11-30'])
if __name__=='__main__':
    dff=rates();D=noon('old');S=sigs(D);d=D.index;m1=(d>='2015-04-01')&(d<'2018-07-01');m2=(d>='2018-07-01')&(d<'2021-07-01');K=list(S);s=np.array([min(sh((y:=pnl(D,S[k],dff,.0106,False))[m1]),sh(y[m2])) for k in K]);cn=np.array([min((S[k][m1]!=0).sum(),(S[k][m2]!=0).sum()) for k in K]);ok=[i for i in np.argsort(-s) if cn[i]>=30];top=[K[i] for i in ok[:8]]
    print('通り',len(K),'回数で外れた',len(K)-len(ok),'両方プラス',int((s>0).sum()));N_=noon('now');SN=sigs(N_);V=noon('22');SV=sigs(V);f=lambda y:round(sh(y),2);q=lambda w,a,b,**z:pnl(N_,w,dff,**{'cost':400.,**z})[a:str((pd.Timestamp(b)-pd.Timedelta('1D')).date())];v=lambda w:pnl(V,w,dff,400.)['2021-10-01':'2022-12-31']
    for k in top: print(k,'選ぶ',round(s[K.index(k)],2),'回数',cn[K.index(k)],'2023-26',f(q(SN[k],*SEG[-1][1:])),'21-22',f(v(SV[k])))
    w=W(SN,top);seg={k:f(q(w,a,b)) for k,a,b in SEG};vv=f(v(W(SV,top)));al=np.array([sh(q(SN[k],*SEG[-1][1:])) for k in K]);print('全体の中央',round(np.median(al),2),'順位相関',round(float(pd.Series(s).rank().corr(pd.Series(al).rank())),2),'材料ごとの中央',{n:round(float(np.median([al[i] for i,k in enumerate(K) if k[0]==n])),2) for n in SR})
    rng=np.random.default_rng(68);L=[K[i] for i in ok];J=[('r',0,[L[i] for i in rng.choice(len(L),8,replace=False)]) for _ in range(5000)]+[('s',x,top) for x in range(5,205)]
    with ProcessPoolExecutor(4,initializer=init) as P: z=np.array(list(P.map(one,J,chunksize=50)))
    p1,p2=(z[:5000]<seg['全']).mean()*100,(z[5000:]<seg['全']).mean()*100
    F,ms,w0,st=load('now');y0=r60.daily(r60.run(w0.astype(float),*[F[c].values.astype(float) for c in('bo','bc')],st,np.full(len(F),200.),np.zeros(len(F))),ms);y0.index=pd.DatetimeIndex(y0.index).tz_localize(None);y=q(w,*SEG[-1][1:]);co=float(y.resample('W').sum().to_frame('a').join(y0.resample('W').sum().rename('b'),how='inner').corr().iloc[0,1])
    print('上位8をまとめた形',seg,'21-22',vv,'費用0',f(q(w,*SEG[-1][1:],cost=0.)),'平均の持ち高',round(float(w.mean()),2),'無作為 中央',round(float(np.median(z[:5000])),2),'順位',round(p1,1),'ずらし 中央',round(float(np.median(z[5000:])),2),'順位',round(p2,1),'週の相関',round(co,2))
    print('★' if seg['全']>=.7 and sum(seg[k]>0 for k in seg if k!='全')>=4 and vv>0 and min(p1,p2)>=95 and co<=.5 else '通過なし');print('終了')
