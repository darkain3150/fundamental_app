"""65巡目: 以前の期間だけで選んだ形の組を、口座で測る。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,r60,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
import r63,r64
from r61 import load,rates,SEG
from r64 import pnl,sh
A0,A1,A2='2015-04-01','2018-07-01','2021-07-01'
def clock(which,top):
    """63巡目の形の持ち高を5分足に並べる(平均)"""
    F,ms,w,st=load(which);N=r60.width(F);mo,_=r63.opens(which,F);q=g.ny(ms);d=q.normalize();k=q.hour.values*2+q.minute.values//30;on=q.minute.values%30==0;days=pd.date_range(d.min(),d.max(),freq='D');sl=(d-days[0]).days.values*48+k;n=len(days)*48
    P,S,W=np.full(n,np.nan),np.full(n,np.nan),np.full(n,np.nan);P[sl[on]]=mo[on];S[sl[on]]=st[on];W[sl[on]]=N[on];past=pd.Series(P).ffill(limit=100).values;wd=days.dayofweek.values.repeat(48);o=np.zeros(n+100)
    for a,t,h in top:
        s=np.ones(n)*(1 if a==0 else -1) if a<2 else np.sign(P-np.r_[np.full((L:=(h,48,336)[(a-2)//2]),np.nan),past[:-L]])*(1 if a%2==0 else -1)
        s=np.where((np.arange(n)%48==t)&(S==0)&np.isfinite(P)&(W>0)&(wd<5),s,np.nan);s=np.nan_to_num(s/W)
        for j in range(h): o[j:j+n]+=s/len(top)
    return o[sl]
def picks():
    dff=rates();T=r63.table('old',dff,.0106,False);s=np.minimum(r63.sh(T[A0:'2018-06-30']),r63.sh(T['2018-07-01':'2021-06-30']));s[(T!=0).sum()<300]=np.nan;t1=list(s.sort_values(ascending=False).index[:20])
    A=r64.sigs('old');v=pd.Series({k:min(sh(pnl(A,w,dff,a,b,.0053,True)) for a,b in((A0,A1),(A1,A2))) for k,w in A['S'].items()});return dff,A,t1,list(v.sort_values(ascending=False).index[:10])
def job(s): import r57;return [r for a in(0.,1.,2.) for r in _one(s,a)]
def _one(s,a):
    import r57,r56;x=r56.hist(s,a,W);return [r57.life(x[0]+x[1],*x[2:],float(t),fl,200.,None) for a2,fl,t in r56.JJ if a2==a]
def init(w): global W;W=w
if __name__=='__main__':
    dff,A,t1,t2=picks();u,v=clock('old',t1),sum(A['S'][k] for k in t2);sd=lambda w:pnl(A,w,dff,A0,A2,.0053,True).std();c=(1/sd(u),1/sd(v));z=c[0]*u+c[1]*v;sc=sd(z)*252**.5;y=[pnl(A,x,dff,A0,A2,.0053,True) for x in(u,v)];print('以前の期間 時刻',round(sh(y[0]),2),'流れ',round(sh(y[1]),2),'組',round(sh(pnl(A,z,dff,A0,A2,.0053,True)),2),'2つの相関',round(float(y[0].corr(y[1])),2))
    mk=lambda wh,D:(c[0]*clock(wh,t1)+c[1]*sum(D['S'][k] for k in t2))/sc
    V=r64.sigs('22');x=mk('22',V);v22=round(sh(pnl(V,x,dff,'2021-10-01','2023-01-01',200.)),2);B=r64.sigs('now');w=mk('now',B);w0=np.load(g.R+'rb_sig.npz')['w'];ya,yb=[pnl(B,q,dff,'2023-04-01','2026-12-01',200.) for q in(w,w0)]
    print('組 2023-26',{k:round(sh(pnl(B,w,dff,'2023-04-01' if k in('最後','全') else a,b,200.)),2) for k,a,b in SEG},'21-22',v22,'今の組との相関',round(float(ya.corr(yb)),2),'今の揺れ%/以前',round(float(ya.std()*252**.5),2))
    y=[pnl(B,q,dff,'2023-04-01','2026-12-01',200.) for q in(clock('now',t1),sum(B['S'][k] for k in t2))];print('部品 時刻・流れ',[round(sh(q),2) for q in y],'相関',round(float(y[0].corr(y[1])),2),flush=True);del A,V,B
    import r56;assert len(w)==len(r56.C) and (np.load(g.R+'rb_sig.npz')['ms']==r56.r23.TS).all();init(w)
    with ProcessPoolExecutor(4,initializer=init,initargs=(w,)) as P: X=np.array(list(P.map(job,range(int(sys.argv[1]) if len(sys.argv)>1 else 500),chunksize=5)),float)
    T=r56.table(job(-1),X);print(T[T.下限==0].round(2).to_string());print('通過',(T.通過=='★').sum(),'21-22プラス',v22>0);print('終了')
